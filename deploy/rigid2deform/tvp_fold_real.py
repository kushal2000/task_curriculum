"""The TinyVP plate-fold student on real inputs: numpy only (no torch, no MuJoCo), so it runs on the robot PC.

Pieces, used by policy_tvp_real.py:
  load_bundle(dir)  the deploy bundle (policy/tvp/fold_cam_a_mem8/: the int8 blob, its crc, meta.json)
  CloudImage        the perception node's point_cloud (base frame, the cloth alone, at most 1024 points) -> the 64 x 48
                    plates-only depth image of training's camera (cam_a's crop): every point projected into the crop,
                    splatted over the pixels within splat_m / 2 of it (in the plane at its depth), nearest point kept
                    per pixel (z-buffer), then one pass that fills an empty pixel with 5 or more filled neighbours (the
                    holes the random 1024-point subsample leaves inside the plates; edges do not grow). Encoding as
                    training's (tvp_fold/src/plate_depth.py): (z_far - z) / (z_far - z_near) on a hit, 0 elsewhere,
                    8 bits. The cloud is in the base frame, so the image is taken from training's camera pose, not
                    the real camera's: only which points the real cameras see changes it.
  GrayQuantizer     the image (48 x 64 uint8) + 103 + mem proprio values -> the int8 frame bytes the blob takes
                    (tinyvp.tvp.inputs.InputQuantizer for a gray blob, float32 in the same operation order).
  FoldStep          the 60 Hz step around the chip (tinyvp.hil.g1_low.G1E2E's scheme): a worker thread runs the
                    chip on this tick's inputs; the output used at a tick is the one computed from the previous
                    tick's inputs (one tick late), or, with sync, this tick's if it comes within sync_wait_s. The
                    memory outputs go through tanh and are fed back as the last mem proprio inputs; zero, and the
                    chip's frame cache reset, at an episode's start. No output for max_miss ticks in a row: hold.
"""

from __future__ import annotations

import json
import math
import threading
import time
import zlib
from pathlib import Path

import numpy as np

N_ACT = 27


def load_bundle(path) -> tuple[dict, bytes]:
    """(meta, blob bytes); the blob's crc32 checked against meta.json and the .crc file."""
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    blob = (d / meta["blob"]).read_bytes()
    crc = zlib.crc32(blob) & 0xFFFFFFFF
    if len(blob) != int(meta["blob_bytes"]) or f"{crc:08x}" != meta["file_crc32"]:
        raise SystemExit(f"[tvp] {d / meta['blob']}: {len(blob)} B, crc32 {crc:08x}; meta.json says "
                         f"{meta['blob_bytes']} B, {meta['file_crc32']}: not the bundle's blob")
    crc_file = d / (Path(meta["blob"]).stem + ".crc")
    if crc_file.exists() and crc_file.read_text().split()[0] != meta["file_crc32"]:
        raise SystemExit(f"[tvp] {crc_file} does not match meta.json")
    return meta, blob


class CloudImage:
    """point_cloud xyz (N, 3), base frame -> (48, 64) uint8 of training's camera crop (see the module docstring)."""

    def __init__(self, meta: dict, splat_m: float | None = None, fill_min: int | None = None, mode: str | None = None):
        c = meta["camera"]["crop"]
        self.f, self.cx, self.cy = float(c["f"]), float(c["cx"]), float(c["cy"])
        self.w, self.h, self.zn, self.zf = int(c["w"]), int(c["h"]), float(c["z_near"]), float(c["z_far"])
        self.o = np.asarray(meta["camera"]["pos_base"], np.float64)
        self.r = np.asarray(meta["camera"]["rot"], np.float64)          # camera -> base; rays: r @ (x, y, 1)
        im = meta["image_from_cloud"]
        self.splat_m = float(im["splat_m"] if splat_m is None else splat_m)
        self.fill_min = int(im["fill_min"] if fill_min is None else fill_min)
        self.mode = str(mode or im.get("mode", "zmin"))   # zmin: the nearest point's depth over its square splat;
        # near: per pixel, the points within splat_m / 2 of its centre's ray on the front surface (at most GATE_M
        # behind the nearest), averaged with weights 1 / pixel distance: the pixel's depth at its centre, as the ray cast

    GATE_M = 0.02

    def depth(self, xyz) -> np.ndarray:
        """Camera depth (H, W), inf where no point lands."""
        p = (np.asarray(xyz, np.float64) - self.o) @ self.r              # R^T (p - o)
        p = p[p[:, 2] > 0.05]
        z = p[:, 2]
        u, v = self.f * p[:, 0] / z + self.cx, self.f * p[:, 1] / z + self.cy
        if self.mode == "near":
            return self._fill(self._near(u, v, z))
        rad = np.maximum(0.5 * self.splat_m * self.f / z, 0.5)           # px; at least the pixel the point is in
        k = int(math.ceil(float(rad.max(initial=0.5)))) if len(z) else 0
        zb = np.full(self.h * self.w, np.inf)
        iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        for dv in range(-k, k + 1):
            for du in range(-k, k + 1):
                pu, pv = iu + du, iv + dv
                ok = ((np.abs(pu + 0.5 - u) <= rad) & (np.abs(pv + 0.5 - v) <= rad)
                      & (pu >= 0) & (pu < self.w) & (pv >= 0) & (pv < self.h))
                np.minimum.at(zb, pv[ok] * self.w + pu[ok], z[ok])
        return self._fill(zb.reshape(self.h, self.w))

    def _near(self, u, v, z) -> np.ndarray:
        rad = 0.5 * self.splat_m * self.f / z
        k = int(math.ceil(float(rad.max(initial=0.5)))) if len(z) else 0
        iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        pix, zz, dd = [], [], []
        for dv in range(-k, k + 1):
            for du in range(-k, k + 1):
                pu, pv = iu + du, iv + dv
                d = np.hypot(pu + 0.5 - u, pv + 0.5 - v)
                ok = (d <= rad) & (pu >= 0) & (pu < self.w) & (pv >= 0) & (pv < self.h)
                pix.append(pv[ok] * self.w + pu[ok]), zz.append(z[ok]), dd.append(d[ok])
        pix, zz, dd = np.concatenate(pix), np.concatenate(zz), np.concatenate(dd)
        n = self.h * self.w
        zmin = np.full(n, np.inf)
        np.minimum.at(zmin, pix, zz)
        front = zz <= zmin[pix] + self.GATE_M
        wt = 1.0 / (dd[front] + 0.05)
        sw, swz = np.bincount(pix[front], wt, n), np.bincount(pix[front], wt * zz[front], n)
        with np.errstate(all="ignore"):
            zb = np.where(sw > 0, swz / sw, np.inf)
        return zb.reshape(self.h, self.w)

    def _fill(self, zb: np.ndarray) -> np.ndarray:
        if self.fill_min > 0:
            pad = np.pad(zb, 1, constant_values=np.inf)
            nb = np.stack([pad[1 + dv:1 + dv + self.h, 1 + du:1 + du + self.w]
                           for dv in (-1, 0, 1) for du in (-1, 0, 1) if dv or du])
            fin = np.isfinite(nb)
            hole = ~np.isfinite(zb) & (fin.sum(0) >= self.fill_min)
            med = np.where(fin, nb, np.nan)
            with np.errstate(all="ignore"):
                fillv = np.nanmedian(med[:, hole], axis=0) if hole.any() else np.zeros(0)
            zb[hole] = fillv
        return zb

    def encode(self, z: np.ndarray) -> np.ndarray:
        hit = np.isfinite(z)
        val = np.clip((self.zf - np.where(hit, z, 0.0)) / (self.zf - self.zn), 0.0, 1.0)
        return np.round(np.where(hit, val, 0.0) * 255.0).astype(np.uint8)

    def __call__(self, xyz) -> np.ndarray:
        return self.encode(self.depth(xyz))


class GrayQuantizer:
    """tinyvp.tvp.inputs.InputQuantizer for the fold blob (gray, one channel, the 48-row band of a 64 x 64 frame),
    float32 in torch's operation order: the image as gray replicated to RGB, Rec.601 luma, - 0.5, rows, scale."""

    def __init__(self, q: dict):
        self.h, self.w, self.c = q["img_shape"]
        if not q.get("gray") or self.c != 1:
            raise ValueError("GrayQuantizer: one gray channel (the cam_a blob)")
        self.res, self.rows = int(q["res"]), q.get("rows")
        self.si, self.zi = np.float32(q["img_scale"]), np.float32(q["img_zp"] + 128)
        self.prop_dim = int(q["prop_dim"])
        self.sp, self.zp = np.float32(q["prop_scale"]), np.float32(q["prop_zp"] + 128)
        self.pm = np.asarray(q.get("prop_mult") or [1.0] * self.prop_dim, np.float32)
        self.frame_bytes, self.img_offset = int(q["frame_bytes"]), int(q["img_offset"])
        self.row0 = int(q["row0"])

    def quantize(self, band_u8: np.ndarray, proprio) -> tuple[np.ndarray, np.ndarray]:
        full = np.zeros((self.res, self.res), np.uint8)
        full[self.row0:self.row0 + band_u8.shape[0]] = band_u8
        x = full.astype(np.float32) / np.float32(255.0)
        g = np.float32(0.299) * x + np.float32(0.587) * x + np.float32(0.114) * x
        g = g - np.float32(0.5)
        if self.rows:
            g = g[self.rows[0]:self.rows[1]]
        xi = (np.clip(np.rint(g / self.si) + self.zi, 0, 255) - 128).astype(np.int8)[..., None]
        if xi.shape != (self.h, self.w, self.c):
            raise ValueError(f"image gives {xi.shape}, the blob takes {(self.h, self.w, self.c)}")
        p = np.asarray(proprio, np.float32).reshape(-1)[: self.prop_dim] * self.pm
        pi = (np.clip(np.rint(p / self.sp) + self.zp, 0, 255) - 128).astype(np.int8)
        return xi, pi

    def frame(self, img_q: np.ndarray, prop_q: np.ndarray) -> bytes:
        buf = bytearray(self.frame_bytes)
        buf[: self.prop_dim] = np.asarray(prop_q, np.int8).tobytes()
        buf[self.img_offset:] = np.ascontiguousarray(img_q, np.int8).tobytes()
        return bytes(buf)


class FoldStep:
    """The policy step around the chip. ``chip.infer(req) -> (outputs (27 + mem,), ms)``, req = {frame: bytes,
    img: (48, 64) uint8, prop: float32 (103 + mem,), reset: bool} (the chip reads the bytes; the float stand-in
    the image and values). step() -> (27 actions in [-1, 1], or None = hold the targets; this tick's info)."""

    def __init__(self, meta: dict, chip, quant: GrayQuantizer, max_miss: int = 3, sync: bool = False,
                 wait_s: float = 0.006, sync_wait_s: float = 0.012):
        self.mem, self.chip, self.quant = int(meta["mem"]), chip, quant
        self.max_miss, self.sync, self.wait_s, self.sync_wait_s = int(max_miss), bool(sync), float(wait_s), float(sync_wait_s)
        self._req, self._res = None, None
        self._cv = threading.Condition()
        threading.Thread(target=self._worker, daemon=True).start()
        self.reset()

    def reset(self) -> None:
        """Episode start: memory := 0, no output yet (hold), the chip's frame cache primed by the next request."""
        self.m = np.zeros(self.mem, np.float32)
        self.out = None
        self.step_n, self.misses, self.first, self._pending = 0, 0, True, None
        self.chip_ms = self.trip_ms = float("nan")
        with self._cv:
            self._req, self._res = None, None

    def _worker(self) -> None:
        while True:
            with self._cv:
                while self._req is None:
                    self._cv.wait()
                n, req, t_sub = self._req
                self._req = None
            try:
                y, ms = self.chip.infer(req)
                res = (n, np.asarray(y, np.float32), float(ms), (time.perf_counter() - t_sub) * 1e3, None)
            except Exception as e:  # a link timeout or error: no output for this request
                res = (n, None, float("nan"), float("nan"), repr(e))
            with self._cv:
                self._res = res
                self._cv.notify_all()

    def _collect(self, n: int, wait_s: float):
        t_end = time.perf_counter() + wait_s
        with self._cv:
            while (self._res is None or self._res[0] != n) and time.perf_counter() < t_end:
                self._cv.wait(max(0.0, t_end - time.perf_counter()))
            return self._res if self._res is not None and self._res[0] == n else None

    def _take(self, r) -> None:
        if r is not None and r[1] is not None:
            y = r[1]
            self.out = np.clip(y[:N_ACT], -1.0, 1.0)
            self.m = np.tanh(y[N_ACT:N_ACT + self.mem]).astype(np.float32)
            self.chip_ms, self.trip_ms, self.misses = r[2], r[3], 0
        else:
            self.misses += 1

    def step(self, img_u8: np.ndarray, prop103: np.ndarray):
        info = {}
        if not self.sync and self._pending == self.step_n - 1:      # the output of last tick's inputs
            self._take(self._collect(self.step_n - 1, self.wait_s))
        prop = np.concatenate([np.asarray(prop103, np.float32), self.m]).astype(np.float32)
        t0 = time.perf_counter()
        buf = self.quant.frame(*self.quant.quantize(img_u8, prop))
        info["quant_ms"] = (time.perf_counter() - t0) * 1e3
        with self._cv:
            self._req = (self.step_n, {"frame": buf, "img": img_u8, "prop": prop, "reset": self.first}, time.perf_counter())
            self._cv.notify_all()
        self._pending, self.first = self.step_n, False
        if self.sync:
            self._take(self._collect(self.step_n, self.sync_wait_s))
        self.step_n += 1
        info.update(chip_ms=self.chip_ms, trip_ms=self.trip_ms, misses=self.misses)
        if self.out is None or self.misses >= self.max_miss:
            return None, info
        return self.out.copy(), info


class LinkChip:
    """tinyvp.hil.g1_low's TcpChip (TVP_CHIP=tcp:<port>: the host runtime, chip_server.py) or UsbChip (TVP_CHIP=usb
    or usb:<port>: the Crazyflie) behind FoldStep's request dict."""

    def __init__(self, spec: str, meta: dict, timeout_s: float = 0.030):
        from tinyvp.hil.g1_low import TcpChip, UsbChip
        kind, _, arg = spec.partition(":")
        n_out = N_ACT + int(meta["mem"])
        if kind == "tcp":
            self.c = TcpChip(int(arg or 47031), n_out=n_out)
        elif kind == "usb":
            self.c = UsbChip(arg or None, crc=int(meta["chip_crc32"], 16), timeout=timeout_s)
        else:
            raise SystemExit(f"[tvp] TVP_CHIP={spec}: tcp[:<port>] | usb[:<serial port>] | float:<student.pth>")
        self.kind = kind

    def infer(self, req: dict):
        return self.c.infer(req["frame"], req["reset"])
