"""Verified typed arrays and UTF-8 fields for PLINK input caches."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from ..npy_io import readonly_npy_mmap


FORMAT = "portable-six-state-metadata-v1"
_SHA_CACHE_LIMIT = 4096
# Some shared filesystems expose coarse ctime ticks. A same-size rewrite that
# restores mtime can retain an identity inside that tick. Rehash recent files
# until the timestamp has settled; immutable older metadata keeps the fast path.
_SHA_CACHE_SETTLE_NS = 2_000_000_000
_SHA_CACHE = OrderedDict()
_SHA_METRICS = dict(calls=0, identity_hits=0, content_hashes=0,
                    content_bytes=0, content_hash_seconds=0.0)


def _stat_identity(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _sha(path):
    """Hash once per unchanged file identity; never cache an unbracketed scan."""
    path = Path(path)
    key = str(path.resolve())
    identity = _identity(path)
    _SHA_METRICS["calls"] += 1
    previous = _SHA_CACHE.get(key)
    settled = time.time_ns() - max(identity[3:]) >= _SHA_CACHE_SETTLE_NS
    if previous is not None and previous[0] == identity and settled:
        if _identity(path) != identity:
            raise ValueError("portable file changed during checksum verification")
        _SHA_CACHE.move_to_end(key)
        _SHA_METRICS["identity_hits"] += 1
        return previous[1]
    digest = hashlib.sha256()
    started = time.perf_counter()
    with path.open("rb", buffering=0) as stream:
        if _stat_identity(os.fstat(stream.fileno())) != identity:
            raise ValueError("portable file changed before checksum verification")
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
        if _stat_identity(os.fstat(stream.fileno())) != identity or _identity(path) != identity:
            raise ValueError("portable file changed during checksum verification")
    result = digest.hexdigest()
    _SHA_METRICS["content_hashes"] += 1
    _SHA_METRICS["content_bytes"] += identity[2]
    _SHA_METRICS["content_hash_seconds"] += time.perf_counter()-started
    _SHA_CACHE[key] = (identity, result)
    _SHA_CACHE.move_to_end(key)
    while len(_SHA_CACHE) > _SHA_CACHE_LIMIT:
        _SHA_CACHE.popitem(last=False)
    return result


def _identity(path):
    return _stat_identity(Path(path).stat())


class _ArrayWriter:
    """Append a fixed trailing-shape array without object pickle or padding."""
    def __init__(self, directory, name, dtype, trailing_shape=()):
        self.directory, self.name = Path(directory), name
        self.dtype, self.trailing_shape = np.dtype(dtype), tuple(trailing_shape)
        self.count = 0
        self.raw_path = self.directory / (name + ".raw")
        self.stream = self.raw_path.open("wb")

    def append(self, values):
        values = np.asarray(values)
        if values.shape[1:] != self.trailing_shape or values.dtype != self.dtype:
            raise ValueError("metadata array type or trailing shape changed between chunks")
        self.stream.write(np.ascontiguousarray(values).tobytes())
        self.count += len(values)

    def finish(self):
        self.close()
        path = self.directory / (self.name + ".npy")
        shape = (self.count, *self.trailing_shape)
        expected_bytes = self.dtype.itemsize * math.prod(shape)
        if self.raw_path.stat().st_size != expected_bytes:
            raise ValueError("metadata raw byte count differs from its declared shape")
        # Copy the already ordered bytes behind a standard NPY header. Mapping
        # full chromosome fields here retained hundreds of MB of dirty/resident
        # pages per worker; fixed byte blocks keep this finalization bounded.
        with path.open("wb") as destination, self.raw_path.open("rb") as source:
            np.lib.format.write_array_header_2_0(destination, dict(
                descr=np.lib.format.dtype_to_descr(self.dtype),
                fortran_order=False, shape=shape))
            for block in iter(lambda: source.read(8 * 2**20), b""):
                destination.write(block)
            destination.flush()
            os.fsync(destination.fileno())
        self.raw_path.unlink()
        return dict(kind="dense", file=path.name, dtype=self.dtype.str,
                    shape=[self.count, *self.trailing_shape])

    def close(self):
        self.stream.close()


class _StringWriter:
    def __init__(self, directory, name, dtype, trailing_shape=()):
        self.directory, self.name = Path(directory), name
        self.dtype, self.trailing_shape = np.dtype(dtype), tuple(trailing_shape)
        self.data = (self.directory / (name + ".utf8")).open("wb")
        self.offsets = _ArrayWriter(directory, name + ".offsets", "<u8")
        self.valid = _ArrayWriter(directory, name + ".valid", "|b1")
        self.offsets.append(np.asarray([0], dtype="<u8"))
        self.count = self.bytes_written = self.max_characters = self.max_bytes = self.missing_count = 0

    def append(self, values):
        values = np.asarray(values)
        if values.shape[1:] != self.trailing_shape or values.dtype.kind not in "OUS":
            raise ValueError("metadata text shape or type changed between chunks")
        flat = values.reshape(-1)
        offsets, valid = np.empty(len(flat), dtype="<u8"), np.ones(len(flat), dtype=bool)
        for index, value in enumerate(flat):
            if value is None:
                valid[index] = False
                self.missing_count += 1
                payload = b""
            elif isinstance(value, (str, np.str_)):
                payload = str(value).encode("utf-8")
                self.max_characters = max(self.max_characters, len(value))
            elif isinstance(value, (bytes, np.bytes_)):
                payload = bytes(value)
                self.max_characters = max(self.max_characters, len(payload.decode("utf-8")))
            else:
                raise ValueError("object metadata must contain only strings or None")
            self.data.write(payload)
            self.max_bytes = max(self.max_bytes, len(payload))
            self.bytes_written += len(payload)
            offsets[index] = self.bytes_written
        self.offsets.append(offsets)
        self.valid.append(valid)
        self.count += len(values)

    def finish(self):
        self.data.close()
        dtype = (np.dtype("U%d" % max(1, self.max_characters)) if self.dtype.kind == "U" else
                 np.dtype("S%d" % max(1, self.max_bytes)) if self.dtype.kind == "S" else self.dtype)
        return dict(kind="utf8", file=self.name + ".utf8",
            offsets=self.offsets.finish(), valid=self.valid.finish(),
            shape=[self.count, *self.trailing_shape], original_dtype=dtype.str,
            max_characters=self.max_characters, missing_count=self.missing_count)

    def close(self):
        self.data.close()
        self.offsets.close()
        self.valid.close()


def _value_writer(directory, name, values):
    array = np.asarray(values)
    if array.ndim < 1:
        raise ValueError("variant metadata must have a leading axis")
    if array.dtype.kind in "OUS":
        return _StringWriter(directory, name, array.dtype, array.shape[1:])
    if array.dtype.kind not in "biufc":
        raise ValueError("unsupported metadata dtype")
    return _ArrayWriter(directory, name, array.dtype, array.shape[1:])


def _indices(values, size: int, label: str) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise ValueError(f"{label} must be a one-dimensional integer array")
    result = result.astype(np.int64, copy=False)
    if np.any(result < 0) or np.any(result >= size):
        raise IndexError(f"{label} is outside the genotype dimension")
    # Physical variant requests are usually already strictly ordered. Adjacent
    # comparison proves uniqueness without np.unique's copied sort workspace;
    # arbitrary request order retains the original duplicate check and order.
    if (len(result) > 1 and not np.all(result[1:] > result[:-1])
            and len(np.unique(result)) != len(result)):
        raise ValueError(f"{label} contains duplicate indices")
    return result


class PortableMetadataReader:
    """Read aligned fields lazily from a completed metadata directory."""
    sample_axis_kind = "prepared_population"
    def __init__(self, metadata_directory, container_directory, *, verify_checksums=True):
        self.directory = Path(metadata_directory).resolve()
        self._closed = False
        self._arrays, self._identities, self._validated_offsets = {}, {}, set()
        self._verify_checksums = bool(verify_checksums)
        self._metadata_reads = self._checked_files = 0
        self._utf8_index_metrics = dict(ordered_requests=0, reordered_requests=0,
                                       reused_index_requests=0)
        self._metadata_seconds = self._verification_seconds = 0.0
        self._sha_baseline = dict(_SHA_METRICS)
        self._sample_lookup = None
        self._annotation_cache_metrics = {}
        raw = (self.directory / "manifest.json").read_bytes()
        if (self.directory / "COMPLETE").read_text() != hashlib.sha256(raw).hexdigest():
            raise ValueError("portable metadata completion marker differs")
        self._metadata_manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.manifest = json.loads(raw)
        if self.manifest.get("format") != FORMAT or self.manifest.get("schema_version") != 1:
            raise ValueError("unsupported portable metadata format")
        self.n_samples, self.n_variants = self.manifest["n_samples"], self.manifest["n_variants"]
        if any(type(n) is not int or n < 0 for n in (self.n_samples, self.n_variants)):
            raise ValueError("invalid portable metadata dimensions")
        cache = Path(container_directory)
        if _sha(cache / "manifest.json") != self.manifest["genotype_manifest_sha256"]:
            raise ValueError("portable metadata is bound to another genotype cache")
        genotype = json.loads((cache / "manifest.json").read_text())
        if (genotype["m"] != self.n_variants or genotype["n"] != self.n_samples or
                genotype["sample_sha256"] != self.manifest["genotype_sample_axis_sha256"]):
            raise ValueError("portable metadata/genotype physical axes differ")
        self._manifest_identity = _identity(self.directory / "manifest.json")
        self.genotype_raw_memory_bytes = 0
        self.genotype_max_gap_layers = 0
        self.ploidy = 2
        samples = self._array(self.manifest["sample_ids"])
        if samples.shape != (self.n_samples,) or samples.dtype.hasobject:
            raise ValueError("portable sample identifier geometry differs")
        if self.manifest["sample_identifier_format"] == "fid_iid_json":
            from ..identity import sample_keys, validate_sample_pairs
            pairs = validate_sample_pairs(self._array(self.manifest["sample_pairs"]),
                                          where="prepared sample pairs")
            if pairs.shape[0] != self.n_samples or not np.array_equal(samples, sample_keys(pairs)):
                raise ValueError("prepared FID/IID pairs differ from sample keys")
        else:
            raise ValueError("prepared metadata requires explicit FID/IID sample pairs")
        if len(np.unique(samples)) != self.n_samples:
            raise ValueError("portable sample identifiers are not unique")
        source_rows = self._array(self.manifest["source_sample_rows"])
        if (source_rows.dtype != np.int64 or source_rows.shape != (self.n_samples,) or
                np.any(source_rows < 0) or np.any(source_rows >= self.manifest["n_source_samples"]) or
                hashlib.sha256(source_rows.astype("<i8").tobytes()).hexdigest() != genotype["sample_sha256"]):
            raise ValueError("portable original physical sample axis differs")

    def _path(self, name):
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("portable field file must be a single relative filename")
        path = (self.directory / name).resolve()
        if path.parent != self.directory:
            raise ValueError("portable field escaped metadata directory")
        return path

    def _verify(self, name):
        if self._closed:
            raise ValueError("portable metadata reader is closed")
        if _identity(self.directory / "manifest.json") != self._manifest_identity:
            raise ValueError("immutable portable metadata manifest changed")
        path = self._path(name)
        spec = self.manifest["files"].get(name)
        if spec is None:
            raise ValueError("unmanifested portable metadata file")
        identity = _identity(path)
        if name in self._identities:
            if identity != self._identities[name]:
                raise ValueError("immutable portable metadata file changed")
            return path
        started = time.perf_counter()
        if identity[2] != spec["size"] or (self._verify_checksums and _sha(path) != spec["sha256"]):
            raise ValueError("portable metadata file checksum or size differs")
        if _identity(path) != identity:
            raise ValueError("portable metadata changed during verification")
        self._verification_seconds += time.perf_counter() - started
        self._checked_files += 1
        self._identities[name] = identity
        return path

    def _array(self, name):
        path = self._verify(name)
        if name not in self._arrays:
            value = readonly_npy_mmap(path)
            if _identity(path) != self._identities[name]:
                raise ValueError("immutable portable metadata file changed")
            self._arrays[name] = value
        return self._arrays[name]

    def _read(self, spec, indices):
        shape = tuple(spec["shape"])
        if spec["kind"] == "dense":
            values = self._array(spec["file"])
            if values.shape != shape or values.dtype.str != spec["dtype"]:
                raise ValueError("portable dense field geometry differs")
            return values if indices is None else values[indices]
        if spec["kind"] == "utf8":
            # Retain the authenticated read-only mappings as zero-copy base
            # ndarray views. A scalar memmap lookup otherwise invokes its
            # Python subclass wrapper for every decoded offset and validity
            # flag, although no new mapped view is needed for those scalars.
            offsets = np.asarray(self._read(spec["offsets"], None))
            valid = np.asarray(self._read(spec["valid"], None))
            flat_count = int(np.prod(shape, dtype=np.int64))
            path = self._verify(spec["file"])
            if offsets.shape != (flat_count + 1,) or valid.shape != (flat_count,) or int(offsets[-1]) != path.stat().st_size:
                raise ValueError("portable UTF8 field geometry differs")
            if spec["file"] not in self._validated_offsets:
                if np.any(offsets[1:] < offsets[:-1]) or int(offsets[0]) != 0:
                    raise ValueError("portable UTF8 offsets are not ordered")
                self._validated_offsets.add(spec["file"])
            selected_count = shape[0] if indices is None else len(indices)
            width = int(np.prod(shape[1:], dtype=np.int64))
            original_dtype = np.dtype(spec["original_dtype"])
            result = np.empty((selected_count, *shape[1:]), dtype=original_dtype if original_dtype.kind in "US" else object)
            target = result.reshape((selected_count, width))
            # Coalesce nearby requests into bounded byte windows. Whole-field
            # reads use at most 65536 rows per pread; sparse order is retained.
            # Complete fields (notably QC) need no full-length request/order
            # arrays: their offsets and values are already in physical order.
            if indices is None:
                order = sorted_indices = None
                request_count = flat_count
            else:
                ordered = len(indices) < 2 or np.all(indices[1:] > indices[:-1])
                if ordered:
                    # Single blocks and gene masks already use physical order.
                    # Scalar fields reuse their exact axis without expanded,
                    # sorting or gather arrays. Wider fields retain row-major
                    # expansion; only the redundant stable sort is omitted.
                    order = None
                    sorted_indices = (indices if width == 1 else
                        (indices[:, None] * width + np.arange(width)).reshape(-1))
                    self._utf8_index_metrics["ordered_requests"] += 1
                    self._utf8_index_metrics["reused_index_requests"] += int(width == 1)
                else:
                    flat_indices = (indices[:, None] * width + np.arange(width)).reshape(-1)
                    order = np.argsort(flat_indices, kind="stable")
                    sorted_indices = flat_indices[order]
                    self._utf8_index_metrics["reordered_requests"] += 1
                request_count = len(sorted_indices)
            flat_target = target.reshape(-1)
            with path.open("rb", buffering=0) as stream:
                begin_at = 0
                while begin_at < request_count:
                    first = begin_at if sorted_indices is None else int(sorted_indices[begin_at])
                    byte_start = int(offsets[first])
                    stop = min(request_count, begin_at + 65536)
                    candidate_ends = (offsets[begin_at + 1:stop + 1] if sorted_indices is None else
                                      offsets[sorted_indices[begin_at:stop] + 1])
                    # A single unusually long string remains legal, but does
                    # not cause adjacent requests to expand a larger window.
                    stop = begin_at + max(1, int(np.searchsorted(candidate_ends, byte_start + 16 * 2**20, side="right")))
                    last = stop - 1 if sorted_indices is None else int(sorted_indices[stop - 1])
                    byte_end = int(offsets[last + 1])
                    payload = os.pread(stream.fileno(), byte_end - byte_start, byte_start)
                    if len(payload) != byte_end - byte_start:
                        raise ValueError("short portable UTF8 read")
                    for position in range(begin_at, stop):
                        index = position if sorted_indices is None else int(sorted_indices[position])
                        left, right = int(offsets[index]) - byte_start, int(offsets[index + 1]) - byte_start
                        value = payload[left:right]
                        destination = position if order is None else order[position]
                        flat_target[destination] = ((value if original_dtype.kind == "S" else value.decode("utf-8"))
                                                    if valid[index] else None)
                    begin_at = stop
            return result
        if spec["kind"] == "ragged":
            offsets = self._read(spec["offsets"], None)
            if offsets.shape != (shape[0] + 1,) or int(offsets[0]) != 0:
                raise ValueError("portable ragged offsets differ")
            key = spec["offsets"]["file"]
            if key not in self._validated_offsets:
                if np.any(offsets[1:] < offsets[:-1]):
                    raise ValueError("portable ragged offsets differ")
                self._validated_offsets.add(key)
            if int(offsets[-1]) != spec["values"]["shape"][0]:
                raise ValueError("portable ragged values dimension differs")
            selected = np.arange(shape[0]) if indices is None else indices
            lengths = np.asarray(offsets[selected + 1] - offsets[selected], dtype=np.int64)
            indices = np.concatenate([np.arange(int(offsets[row]), int(offsets[row + 1])) for row in selected]) if len(selected) else np.empty(0, dtype=np.int64)
            values = self._read(spec["values"], indices)
            stops = np.concatenate(([0], np.cumsum(lengths)))
            return [values[stops[index]:stops[index + 1]] for index in range(len(selected))]
        raise ValueError("unknown portable metadata field encoding")

    def sample_ids(self):
        return np.asarray(self._array(self.manifest["sample_ids"]), dtype=str)

    def sample_indices(self, sample_ids):
        requested = np.asarray(sample_ids, dtype=str)
        if requested.ndim != 1 or len(np.unique(requested)) != len(requested):
            raise ValueError("requested sample identifiers must be a unique vector")
        if self._sample_lookup is None:
            available = self.sample_ids()
            order = np.argsort(available)
            self._sample_lookup = available[order], order
        values, rows = self._sample_lookup
        positions = np.searchsorted(values, requested)
        if np.any(positions >= len(values)) or (len(values) and np.any(values[np.minimum(positions, len(values) - 1)] != requested)):
            raise ValueError("requested sample identifier is absent from portable cache")
        return rows[positions].astype(np.int64)

    def read_ref_alt(self, variant_indices):
        alleles = self.read_field("allele", variant_indices)
        ref, alt = np.empty(len(alleles), dtype=object), np.empty(len(alleles), dtype=object)
        for index, value in enumerate(alleles):
            text = value.decode("utf-8") if isinstance(value, bytes) else str(value)
            ref[index], _, alt[index] = text.partition(",")
        return ref, alt

    def read_field(self, path, variant_indices=None):
        indices = None if variant_indices is None else _indices(variant_indices, self.n_variants, "variant_indices")
        if path in ("$ref", "$alt", "$num_allele"):
            selected = np.arange(self.n_variants, dtype=np.int64) if indices is None else indices
            if path == "$num_allele":
                return np.asarray([(value.decode("utf-8") if isinstance(value, bytes) else str(value)).count(",") + 1
                                   for value in self.read_field("allele", selected)], dtype=np.int64)
            ref, alt = self.read_ref_alt(selected)
            return ref if path == "$ref" else alt
        if path not in self.manifest["fields"]:
            raise KeyError("field is absent from portable metadata")
        started = time.perf_counter()
        values = self._read(self.manifest["fields"][path], indices)
        self._metadata_reads += 1
        self._metadata_seconds += time.perf_counter() - started
        return values

    def close(self):
        if self._closed:
            return
        try:
            for name in self._identities:
                self._verify(name)
        finally:
            self._arrays.clear()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise ValueError("portable metadata reader is closed")
        return self

    def __exit__(self, *_):
        self.close()
