from dataclasses import dataclass
from typing import Optional

import mlx.core as mx

from .kv_cache import TinyKvCache


@dataclass
class PagedKvMetadata:
    # Runtime metadata consumed by paged_attention().
    # key_pages/value_pages are physical page buffers, while block_table maps
    # each request's logical page index to a physical page id.
    key_pages: mx.array
    value_pages: mx.array
    block_table: mx.array
    context_lens: mx.array
    page_size: int
    mask: mx.array | str | None = None


class TinyKvPagedPool:
    def __init__(self, page_size: int = 128):
        assert page_size > 0, "Page size must be greater than 0"
        self.page_size = page_size
        self.key_pages = None
        self.value_pages = None
        self.free_page_ids = []
        self.used_page_ids = set()
        self.num_allocated_pages = 0

    @property
    def num_pages(self) -> int:
        return self.num_allocated_pages

    @property
    def num_free_pages(self) -> int:
        return len(self.free_page_ids)

    def allocate_page(self) -> int:
        if self.free_page_ids:
            page_id = self.free_page_ids.pop()
        else:
            page_id = self.num_pages
            self.num_allocated_pages += 1
        self.used_page_ids.add(page_id)
        return page_id

    def read_page(self, page_id: int) -> tuple[mx.array, mx.array]:
        if self.key_pages is None or self.value_pages is None:
            raise ValueError(f"Page {page_id} has no storage")

        if page_id not in self.used_page_ids:
            raise ValueError(f"Page ID {page_id} is not allocated")

        return (
            self.key_pages[page_id : page_id + 1],
            self.value_pages[page_id : page_id + 1],
        )

    def _ensure_page_storage(self, key: mx.array, value: mx.array) -> None:
        B, H, _, D = key.shape
        assert B == 1

        if self.key_pages is None or self.value_pages is None:
            # Initialize storage with the first page
            self.key_pages = mx.zeros(
                (self.num_pages, H, self.page_size, D), dtype=key.dtype
            )
            self.value_pages = mx.zeros(
                (self.num_pages, H, self.page_size, D), dtype=value.dtype
            )
            return

        assert self.key_pages.shape[1:] == (H, self.page_size, D)
        assert self.value_pages.shape == self.key_pages.shape
        assert self.key_pages.dtype == key.dtype
        assert self.value_pages.dtype == value.dtype

        if self.key_pages.shape[0] >= self.num_pages:
            return  # Storage is sufficient for current pages

        old_pages = self.key_pages.shape[0]
        new_key_pages = mx.zeros(
            (self.num_pages, H, self.page_size, D), dtype=key.dtype
        )
        new_value_pages = mx.zeros(
            (self.num_pages, H, self.page_size, D), dtype=value.dtype
        )

        # clone old data to new storage
        new_key_pages[:old_pages, :, :, :] = self.key_pages
        new_value_pages[:old_pages, :, :, :] = self.value_pages

        self.key_pages = new_key_pages
        self.value_pages = new_value_pages

    def write_page_slice(
        self,
        page_id: int,
        start: int,
        key: mx.array,
        value: mx.array,
    ) -> None:
        assert key.shape == value.shape
        B, H, S, D = key.shape
        assert B == 1

        assert 0 < S <= self.page_size, "Slice size exceeds page size"

        if page_id not in self.used_page_ids:
            raise ValueError(f"Page ID {page_id} is not allocated")

        self._ensure_page_storage(key, value)

        assert self.key_pages is not None

        assert self.value_pages is not None
        assert self.key_pages.shape[1:] == (H, self.page_size, D)
        assert self.value_pages.shape == self.key_pages.shape

        end = start + S
        assert 0 <= start <= self.page_size
        assert end <= self.page_size

        self.key_pages[page_id, :, start:end, :] = key[0]
        self.value_pages[page_id, :, start:end, :] = value[0]

    def free_page(self, page_id: int) -> None:
        if page_id not in self.used_page_ids:
            raise ValueError(f"Page ID {page_id} is not allocated")

        self.used_page_ids.remove(page_id)
        self.free_page_ids.append(page_id)


class TinyKvPagedCache(TinyKvCache):
    def __init__(self, pool: TinyKvPagedPool):
        self.pool = pool
        self.page_size = self.pool.page_size
        self.page_ids: list[int] = []
        self.page_lens: list[int] = []
        self.offset = 0

    @property
    def num_pages(self) -> int:
        return len(self.page_ids)

    def _append_chunk(self, key: mx.array, value: mx.array) -> None:
        assert key.shape == value.shape
        B, H, S, D = key.shape
        assert B == 1

        start = 0

        if self.page_ids and self.page_lens[-1] < self.page_size:
            page_id = self.page_ids[-1]
            page_start = self.page_lens[-1]
            take = min(S, self.page_size - page_start)

            self.pool.write_page_slice(
                page_id,
                page_start,
                key[:, :, start : start + take, :],
                value[:, :, start : start + take, :],
            )

            self.page_lens[-1] += take
            start += take

        while start < S:
            page_id = self.pool.allocate_page()
            take = min(S - start, self.page_size)

            self.pool.write_page_slice(
                page_id,
                0,
                key[:, :, start : start + take, :],
                value[:, :, start : start + take, :],
            )

            self.page_ids.append(page_id)
            self.page_lens.append(take)
            start += take

        self.offset += S

    def gather_dense(self) -> tuple[mx.array, mx.array]:
        assert self.offset > 0, "No data in cache to gather"

        key_chunks = []
        value_chunks = []

        for page_id, page_len in zip(self.page_ids, self.page_lens):
            key_page, value_page = self.pool.read_page(page_id)
            key_chunks.append(key_page[:, :, :page_len, :])
            value_chunks.append(value_page[:, :, :page_len, :])

        if len(key_chunks) == 1:
            return key_chunks[0], value_chunks[0]

        return mx.concat(key_chunks, axis=2), mx.concat(value_chunks, axis=2)

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        assert key.shape == value.shape

        self._append_chunk(key, value)
        dense_key, dense_value = self.gather_dense()

        return dense_key, dense_value, self.offset, mask

    def block_table(self, max_pages: int | None = None) -> mx.array:
        if max_pages is None:
            max_pages = len(self.page_ids)

        assert max_pages >= self.num_pages, (
            "max_pages must be greater than or equal to the number of pages in cache"
        )

        page_ids = self.page_ids + [-1] * (max_pages - len(self.page_ids))
        return mx.array([page_ids], dtype=mx.int32)

    def context_lens(self) -> mx.array:
        return mx.array([self.offset], dtype=mx.int32)

    def paged_metadata(
        self,
        max_pages: int | None = None,
        mask: mx.array | str | None = None,
    ) -> PagedKvMetadata:
        assert self.pool.key_pages is not None
        assert self.pool.value_pages is not None

        return PagedKvMetadata(
            key_pages=self.pool.key_pages,
            value_pages=self.pool.value_pages,
            # Single-request block_table shape is [1, max_pages].
            # It is a lookup table, not an attention score/mask matrix.
            block_table=self.block_table(max_pages=max_pages),
            context_lens=self.context_lens(),
            page_size=self.page_size,
            mask=mask,
        )

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> PagedKvMetadata:
        assert key.shape == value.shape

        self._append_chunk(key, value)

        return self.paged_metadata(mask=mask)

    def rewind(self, n: int):
        assert 0 <= n <= self.offset, "Cannot rewind more than the current offset"

        new_offset = self.offset - n

        if new_offset == 0:
            self.release()
            return

        if new_offset == self.offset:
            return

        target_num_pages = (new_offset + self.page_size - 1) // self.page_size

        while len(self.page_ids) > target_num_pages:
            page_id = self.page_ids.pop()
            self.pool.free_page(page_id)
            self.page_lens.pop()

        last_page_len = new_offset - self.page_size * (target_num_pages - 1)
        self.page_lens[-1] = last_page_len
        self.offset = new_offset

    def release(self):
        for page_id in self.page_ids:
            self.pool.free_page(page_id)

        self.page_ids.clear()
        self.page_lens.clear()
        self.offset = 0
