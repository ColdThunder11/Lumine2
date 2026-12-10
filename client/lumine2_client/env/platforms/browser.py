"""Browser (Chrome DevTools Protocol) platform backend for web cloud gaming.

Controls Chrome/Edge tabs over CDP (``--remote-debugging-port=9222``) so an
unchanged Lumine 2 model server can play browser-based cloud games in the
background without occupying the host's physical mouse/keyboard or requiring
Administrator elevation:

- **Input (`cdp`)**: Sends browser-native ``isTrusted === true`` keyboard, mouse,
  and scroll wheel events via CDP ``Input.dispatchKeyEvent`` /
  ``Input.dispatchMouseEvent``, with ``Emulation.setFocusEmulationEnabled(true)``
  to keep background/occluded cloud gaming tabs active, automatic `<video>`
  coordinate alignment, and Pointer Lock (3D camera) vs. free-cursor UI support.
- **Capture (`cdp_screenshot`, `cdp_video`)**:
  - ``cdp_screenshot`` (default): ``Page.captureScreenshot`` automatically
    clipped to the largest visible ``<video>`` / ``<canvas>`` element.
  - ``cdp_video``: Fast in-page ``<video>`` canvas frame grab with automatic
    fallback to ``cdp_screenshot`` if CORS/DRM prevents canvas readback.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import math
import re
import struct
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from lumine2_client.env.cdp_client import (
    CdpClient,
    CdpError,
    CdpTarget,
    CdpTimeoutError,
    discover_cdp_targets,
    normalize_cdp_http_url,
    select_cdp_target,
)
from lumine2_client.env.mouse_mapping import REFERENCE_MOUSE_SIZE
from lumine2_client.env.platforms.base import (
    BackendConfig,
    CaptureHandle,
    ClosedCallback,
    ErrorCallback,
    FrameCallback,
    InputActuator,
    PlatformBackend,
    PlatformCapabilities,
    TargetInfo,
)

DEFAULT_CDP_URL = "http://127.0.0.1:9222"

# CDP Input.dispatchKeyEvent modifier bitmask.
_CDP_MOD_ALT = 1
_CDP_MOD_CTRL = 2
_CDP_MOD_META = 4
_CDP_MOD_SHIFT = 8

# DOM MouseEvent.buttons bitmask.
_CDP_BTN_LEFT = 1
_CDP_BTN_RIGHT = 2
_CDP_BTN_MIDDLE = 4

_BUTTON_MAP: dict[str, tuple[str, int]] = {
    "left": ("left", _CDP_BTN_LEFT),
    "right": ("right", _CDP_BTN_RIGHT),
    "middle": ("middle", _CDP_BTN_MIDDLE),
}

# (dom_key, dom_code, windowsVirtualKeyCode, location, printable_text)
_KeySpec = tuple[str, str, int, int, str]

CDP_KEY_SPECS: dict[str, _KeySpec] = {
    **{
        chr(c): (chr(c), f"Key{chr(c).upper()}", c - 32, 0, chr(c))
        for c in range(ord("a"), ord("z") + 1)
    },
    **{
        str(d): (str(d), f"Digit{d}", 0x30 + d, 0, str(d))
        for d in range(10)
    },
    **{
        f"f{i}": (f"F{i}", f"F{i}", 0x6F + i, 0, "")
        for i in range(1, 13)
    },
    "space": (" ", "Space", 0x20, 0, " "),
    " ": (" ", "Space", 0x20, 0, " "),
    "enter": ("Enter", "Enter", 0x0D, 0, "\r"),
    "return": ("Enter", "Enter", 0x0D, 0, "\r"),
    "esc": ("Escape", "Escape", 0x1B, 0, ""),
    "escape": ("Escape", "Escape", 0x1B, 0, ""),
    "tab": ("Tab", "Tab", 0x09, 0, ""),
    "backspace": ("Backspace", "Backspace", 0x08, 0, ""),
    "capslock": ("CapsLock", "CapsLock", 0x14, 0, ""),
    "shift": ("Shift", "ShiftLeft", 0x10, 1, ""),
    "shiftleft": ("Shift", "ShiftLeft", 0x10, 1, ""),
    "shiftright": ("Shift", "ShiftRight", 0x10, 2, ""),
    "ctrl": ("Control", "ControlLeft", 0x11, 1, ""),
    "ctrlleft": ("Control", "ControlLeft", 0x11, 1, ""),
    "ctrlright": ("Control", "ControlRight", 0x11, 2, ""),
    "alt": ("Alt", "AltLeft", 0x12, 1, ""),
    "altleft": ("Alt", "AltLeft", 0x12, 1, ""),
    "altright": ("Alt", "AltRight", 0x12, 2, ""),
    "up": ("ArrowUp", "ArrowUp", 0x26, 0, ""),
    "down": ("ArrowDown", "ArrowDown", 0x28, 0, ""),
    "left": ("ArrowLeft", "ArrowLeft", 0x25, 0, ""),
    "right": ("ArrowRight", "ArrowRight", 0x27, 0, ""),
    "insert": ("Insert", "Insert", 0x2D, 0, ""),
    "delete": ("Delete", "Delete", 0x2E, 0, ""),
    "del": ("Delete", "Delete", 0x2E, 0, ""),
    "home": ("Home", "Home", 0x24, 0, ""),
    "end": ("End", "End", 0x23, 0, ""),
    "pageup": ("PageUp", "PageUp", 0x21, 0, ""),
    "pagedown": ("PageDown", "PageDown", 0x22, 0, ""),
    "printscreen": ("PrintScreen", "PrintScreen", 0x2C, 0, ""),
    ";": (";", "Semicolon", 0xBA, 0, ";"),
    "=": ("=", "Equal", 0xBB, 0, "="),
    ",": (",", "Comma", 0xBC, 0, ","),
    "comma": (",", "Comma", 0xBC, 0, ","),
    "-": ("-", "Minus", 0xBD, 0, "-"),
    ".": (".", "Period", 0xBE, 0, "."),
    "/": ("/", "Slash", 0xBF, 0, "/"),
    "`": ("`", "Backquote", 0xC0, 0, "`"),
    "[": ("[", "BracketLeft", 0xDB, 0, "["),
    "\\": ("\\", "Backslash", 0xDC, 0, "\\"),
    "]": ("]", "BracketRight", 0xDD, 0, "]"),
    "'": ("'", "Quote", 0xDE, 0, "'"),
}

_MODIFIER_KEY_BITS: dict[str, int] = {
    "alt": _CDP_MOD_ALT,
    "altleft": _CDP_MOD_ALT,
    "altright": _CDP_MOD_ALT,
    "ctrl": _CDP_MOD_CTRL,
    "ctrlleft": _CDP_MOD_CTRL,
    "ctrlright": _CDP_MOD_CTRL,
    "shift": _CDP_MOD_SHIFT,
    "shiftleft": _CDP_MOD_SHIFT,
    "shiftright": _CDP_MOD_SHIFT,
}

# Idempotent in-page shim (v6) for 3D & 2D cloud gaming over CDP:
# 1. Capture-phase silent recenter: drops synthetic recenter mousemove/pointermove/
#    pointerrawupdate frames so Chromium can reset its internal mouse anchor without
#    snapping the 3D camera backward.
# 2. Pure virtual Pointer Lock while CDP automation is attached: intercepts
#    requestPointerLock() (including own-property copies cached on <video>/<canvas>
#    by cloud SDKs like Tencent Welink, and event-layer targets like Cloud Genshin's
#    `.game-player__event-layer`) without ever requesting OS Pointer Lock, and hides
#    stale CSS cursors on the virtual-locked 3D surface.
#    This prevents Chrome from dropping OS lock on focus changes, which would
#    otherwise trigger cloud SDK `enableReplenishEsc` / `autoGameEsc` and inject
#    spurious ESC keypresses (opening the in-game menu mid-combat).
# 3. Background cloud-gaming UX protection while active: suppresses stray `mouseleave`
#    events on the game viewport/event layer (preventing physical mouse crossings from
#    setting `isOutside = true` and blocking keyboard/pointer-lock inputs) and makes
#    floating cloud-overlay buttons (e.g. `.game-menu-fab`) click-through so top-left
#    in-game UI clicks are never hijacked.
# 4. Complete pre-hook restoration on pause or stop (`uninstall()`): removes all
#    listeners and injected styles, restores original Document/Element Pointer Lock
#    prototypes, strips shadowed own properties on <video>/<canvas>, deletes global
#    shim state, and notifies `pointerlockchange` if virtual lock was active so the
#    page returns 100% to its vanilla pre-hook state for manual human takeover.
_JS_INSTALL_3D_MOUSE_SHIM = r"""(() => {
  const SHIM_VERSION = 6;
  if (window.__lumine2MouseShim && window.__lumine2MouseShim.version === SHIM_VERSION) {
    window.__lumine2MouseShim.enable();
    return { ok: true, reused: true, version: SHIM_VERSION };
  }
  let prevWasLocked = false;
  if (window.__lumine2MouseShim) {
    try {
      const prevStatus = typeof window.__lumine2MouseShim.status === 'function'
        ? window.__lumine2MouseShim.status()
        : null;
      prevWasLocked = Boolean(prevStatus && (prevStatus.virtualLocked || prevStatus.nativeLocked || prevStatus.gameRequestedLock));
    } catch (_) {}
    try {
      if (typeof window.__lumine2MouseShim.uninstall === 'function') {
        window.__lumine2MouseShim.uninstall();
      } else if (typeof window.__lumine2MouseShim.teardown === 'function') {
        window.__lumine2MouseShim.teardown();
      } else if (typeof window.__lumine2MouseShim.disable === 'function') {
        window.__lumine2MouseShim.disable();
      }
    } catch (_) {}
  }

  const state = {
    enabled: true,
    suppressMove: false,
    virtualLockEl: null,
    gameRequestedLock: false,
    lastLockTarget: null,
  };

  const docProto = Document.prototype;
  const elProto = Element.prototype;
  const saved = window.__lumine2MouseShimOrig || (() => {
    const desc = Object.getOwnPropertyDescriptor(docProto, 'pointerLockElement');
    const obj = {
      origDesc: desc,
      origGet: desc && typeof desc.get === 'function' ? desc.get : null,
      origReq: elProto.requestPointerLock,
      hasWebkitReq: 'webkitRequestPointerLock' in elProto,
      origWebkitReq: elProto.webkitRequestPointerLock,
      hasMozReq: 'mozRequestPointerLock' in elProto,
      origMozReq: elProto.mozRequestPointerLock,
      origExit: docProto.exitPointerLock,
    };
    window.__lumine2MouseShimOrig = obj;
    return obj;
  })();

  const { origDesc, origGet, origReq, hasWebkitReq, origWebkitReq, hasMozReq, origMozReq, origExit } = saved;

  const nativeLockedEl = () => {
    try { return origGet ? origGet.call(document) : null; } catch (_) { return null; }
  };

  const STYLE_ID = '__lumine2_mouse_shim_style';
  const ensureShimStyle = () => {
    if (document.getElementById(STYLE_ID)) return;
    try {
      const style = document.createElement('style');
      style.id = STYLE_ID;
      style.textContent =
        '[data-lumine2-virtual-lock="1"], [data-lumine2-virtual-lock="1"] * { cursor: none !important; }\n' +
        '.game-menu-fab, .game-menu-fab * { pointer-events: none !important; opacity: 0 !important; }';
      (document.head || document.documentElement).appendChild(style);
    } catch (_) {}
  };

  const removeCursorHideStyle = () => {
    try {
      for (const node of document.querySelectorAll('[data-lumine2-virtual-lock]')) {
        node.removeAttribute('data-lumine2-virtual-lock');
      }
      const style = document.getElementById(STYLE_ID);
      if (style && style.parentNode) {
        style.parentNode.removeChild(style);
      }
    } catch (_) {}
  };

  const applyCursorHide = (el) => {
    try {
      for (const node of document.querySelectorAll('[data-lumine2-virtual-lock]')) {
        if (node !== el) {
          node.removeAttribute('data-lumine2-virtual-lock');
        }
      }
      if (el && el.setAttribute) {
        ensureShimStyle();
        el.setAttribute('data-lumine2-virtual-lock', '1');
      }
    } catch (_) {}
  };

  const findDedicatedEventLayer = () => {
    try {
      return document.querySelector('.game-player__event-layer');
    } catch (_) {
      return null;
    }
  };

  const notifyEventLayerEntered = () => {
    const layer = findDedicatedEventLayer();
    if (!layer || !layer.dispatchEvent) return;
    try {
      layer.dispatchEvent(new MouseEvent('mouseenter', { bubbles: false, cancelable: false }));
    } catch (_) {}
  };

  const findPrimaryMediaEl = () => {
    let best = null;
    let bestArea = 0;
    for (const el of document.querySelectorAll('video, canvas')) {
      if (el === window.__lumine2GrabCanvas) continue;
      const r = el.getBoundingClientRect();
      const area = Math.max(0, r.width) * Math.max(0, r.height);
      if (area >= 30000 && area > bestArea) {
        bestArea = area;
        best = el;
      }
    }
    return best;
  };

  if (origDesc && origDesc.configurable && origGet) {
    Object.defineProperty(docProto, 'pointerLockElement', {
      configurable: true,
      enumerable: origDesc.enumerable,
      get() {
        if (state.enabled && this === document && state.virtualLockEl) {
          return state.virtualLockEl;
        }
        return origGet.call(this);
      },
    });
  }

  const emitPointerLockChange = () => {
    try { document.dispatchEvent(new Event('pointerlockchange')); } catch (_) {}
  };

  const activateVirtualLock = (el) => {
    if (!state.enabled || !el) return;
    const prev = state.virtualLockEl;
    state.virtualLockEl = el;
    state.gameRequestedLock = true;
    state.lastLockTarget = el;
    applyCursorHide(el);
    // Release any pre-existing native OS pointer lock AFTER setting virtualLockEl so
    // document.pointerLockElement never transiently becomes null (which would cause
    // cloud SDKs like Welink enableReplenishEsc to auto-send ESC).
    if (nativeLockedEl() && typeof origExit === 'function') {
      try { origExit.call(document); } catch (_) {}
    }
    if (prev !== el) {
      emitPointerLockChange();
    }
  };

  const clearVirtualLock = (emitEvent) => {
    const had = Boolean(state.virtualLockEl);
    state.virtualLockEl = null;
    applyCursorHide(null);
    if (had && emitEvent) {
      emitPointerLockChange();
    }
  };

  // Strip shadowed own requestPointerLock properties cached on <video>/<canvas> elements
  // (e.g. Welink SDK does `t.requestPointerLock = t.requestPointerLock || ...` on first click).
  const unshadowMediaPointerLock = (root) => {
    if (!root || !root.querySelectorAll) return;
    for (const el of root.querySelectorAll('video, canvas')) {
      for (const prop of ['requestPointerLock', 'mozRequestPointerLock', 'webkitRequestPointerLock']) {
        if (Object.prototype.hasOwnProperty.call(el, prop)) {
          try { delete el[prop]; } catch (_) {}
        }
      }
    }
    for (const frame of root.querySelectorAll('iframe')) {
      try { if (frame.contentDocument) unshadowMediaPointerLock(frame.contentDocument); } catch (_) {}
    }
  };

  const syncExistingLockState = (preferPrevLocked = false) => {
    unshadowMediaPointerLock(document);
    if (!state.enabled) return;
    ensureShimStyle();
    const eventLayer = findDedicatedEventLayer();
    if (eventLayer) {
      notifyEventLayerEntered();
    }
    const real = nativeLockedEl();
    if (real) {
      activateVirtualLock(real);
      return;
    }
    if (!state.virtualLockEl) {
      if (state.gameRequestedLock && state.lastLockTarget && state.lastLockTarget.isConnected) {
        activateVirtualLock(state.lastLockTarget);
        return;
      }
      // SDKs with a dedicated event layer (e.g. Cloud Genshin's `.game-player__event-layer`)
      // bind Pointer Lock to that overlay DIV and verify `pointerLockElement === eventLayer`
      // inside `isCursorStatusSynced`. Do not fabricate a fake virtual lock on `<video>`;
      // `notifyEventLayerEntered()` lets the SDK request lock on the real event layer itself.
      if (eventLayer) {
        return;
      }
      if (preferPrevLocked) {
        const primary = findPrimaryMediaEl();
        if (primary) {
          activateVirtualLock(primary);
          return;
        }
      }
      let best = null;
      let bestArea = 0;
      for (const el of document.querySelectorAll('video, canvas')) {
        if (el === window.__lumine2GrabCanvas) continue;
        if (el.hasAttribute('data-lumine2-virtual-lock')) continue;
        const r = el.getBoundingClientRect();
        const area = Math.max(0, r.width) * Math.max(0, r.height);
        if (area < 30000) continue;
        try {
          if (String(window.getComputedStyle(el).cursor || '').trim().toLowerCase() === 'none' && area > bestArea) {
            bestArea = area;
            best = el;
          }
        } catch (_) {}
      }
      if (best) {
        activateVirtualLock(best);
      }
    }
  };

  if (typeof origReq === 'function') {
    const wrappedReq = function(...args) {
      state.gameRequestedLock = true;
      state.lastLockTarget = this;
      if (state.enabled) {
        activateVirtualLock(this);
        return Promise.resolve();
      }
      return origReq.apply(this, args);
    };
    elProto.requestPointerLock = wrappedReq;
    if (hasWebkitReq) {
      try { elProto.webkitRequestPointerLock = wrappedReq; } catch (_) {}
    }
    if (hasMozReq) {
      try { elProto.mozRequestPointerLock = wrappedReq; } catch (_) {}
    }
  }

  if (typeof origExit === 'function') {
    docProto.exitPointerLock = function(...args) {
      state.gameRequestedLock = false;
      state.lastLockTarget = null;
      const hadVirtual = Boolean(state.virtualLockEl);
      if (hadVirtual) {
        clearVirtualLock(true);
      } else {
        applyCursorHide(null);
      }
      if (nativeLockedEl()) {
        try { return origExit.apply(this, args); } catch (_) {}
      }
    };
  }

  const onMoveCapture = (e) => {
    if (state.enabled && state.suppressMove) {
      e.stopImmediatePropagation();
    }
  };

  const onMouseLeaveCapture = (e) => {
    if (!state.enabled) return;
    const t = e && e.target;
    if (
      t === document ||
      t === document.documentElement ||
      t === document.body ||
      (t && t.classList && (t.classList.contains('game-player__event-layer') || t.classList.contains('game-player'))) ||
      (t && (t.tagName === 'VIDEO' || t.tagName === 'CANVAS'))
    ) {
      e.stopImmediatePropagation();
    }
  };

  const onPointerLockError = (e) => {
    if (state.enabled && state.gameRequestedLock && state.lastLockTarget) {
      e.stopImmediatePropagation();
      activateVirtualLock(state.lastLockTarget);
    }
  };

  const onPointerLockChange = (e) => {
    if (state.enabled && state.gameRequestedLock && state.lastLockTarget && !nativeLockedEl() && !state.virtualLockEl) {
      state.virtualLockEl = state.lastLockTarget;
      applyCursorHide(state.lastLockTarget);
      e.stopImmediatePropagation();
    }
  };

  window.addEventListener('mousemove', onMoveCapture, true);
  window.addEventListener('pointermove', onMoveCapture, true);
  window.addEventListener('pointerrawupdate', onMoveCapture, true);
  window.addEventListener('mouseleave', onMouseLeaveCapture, true);
  document.addEventListener('mouseleave', onMouseLeaveCapture, true);
  document.addEventListener('pointerlockerror', onPointerLockError, true);
  document.addEventListener('pointerlockchange', onPointerLockChange, true);

  syncExistingLockState(prevWasLocked);

  let uninstalled = false;
  const uninstall = () => {
    if (uninstalled) return;
    uninstalled = true;
    const hadVirtual = Boolean(state.virtualLockEl);
    state.enabled = false;
    state.suppressMove = false;
    state.virtualLockEl = null;
    state.gameRequestedLock = false;
    state.lastLockTarget = null;

    window.removeEventListener('mousemove', onMoveCapture, true);
    window.removeEventListener('pointermove', onMoveCapture, true);
    window.removeEventListener('pointerrawupdate', onMoveCapture, true);
    window.removeEventListener('mouseleave', onMouseLeaveCapture, true);
    document.removeEventListener('mouseleave', onMouseLeaveCapture, true);
    document.removeEventListener('pointerlockerror', onPointerLockError, true);
    document.removeEventListener('pointerlockchange', onPointerLockChange, true);

    removeCursorHideStyle();

    if (origDesc && origDesc.configurable) {
      try { Object.defineProperty(docProto, 'pointerLockElement', origDesc); } catch (_) {}
    }
    if (typeof origReq === 'function') {
      try { elProto.requestPointerLock = origReq; } catch (_) {}
      if (hasWebkitReq) {
        try { elProto.webkitRequestPointerLock = origWebkitReq; } catch (_) {}
      }
      if (hasMozReq) {
        try { elProto.mozRequestPointerLock = origMozReq; } catch (_) {}
      }
    }
    if (typeof origExit === 'function') {
      try { docProto.exitPointerLock = origExit; } catch (_) {}
    }
    // Remove own-property cached wrappers on <video>/<canvas> so elements call native requestPointerLock.
    unshadowMediaPointerLock(document);

    try { delete window.__lumine2MouseShim; } catch (_) { window.__lumine2MouseShim = undefined; }
    try { delete window.__lumine2MouseShimOrig; } catch (_) { window.__lumine2MouseShimOrig = undefined; }

    if (hadVirtual) {
      emitPointerLockChange();
    }
  };

  const shimApi = {
    version: SHIM_VERSION,
    enable() {
      state.enabled = true;
      syncExistingLockState(false);
    },
    uninstall,
    teardown: uninstall,
    disable: uninstall,
    suppress(flag) {
      state.suppressMove = Boolean(flag);
    },
    status() {
      return {
        version: SHIM_VERSION,
        enabled: state.enabled,
        nativeLocked: Boolean(nativeLockedEl()),
        virtualLocked: Boolean(state.virtualLockEl),
        gameRequestedLock: state.gameRequestedLock,
      };
    },
  };
  window.__lumine2MouseShim = shimApi;
  return { ok: true, reused: false, version: SHIM_VERSION };
})()"""

# JS probe that locates the primary cloud-gaming <video> (or fallback <canvas>),
# removes object-fit:contain letterboxing from <video> bounds, and inspects
# viewport/outer window sizes + DPR + Pointer Lock state.
_JS_PROBE_VIEWPORT = r"""(() => {
  const vw = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1280);
  const vh = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 720);
  const ow = Math.max(vw, window.outerWidth || vw);
  const oh = Math.max(vh, window.outerHeight || vh);
  const dpr = Number(window.devicePixelRatio || 1);
  let bestVideo = null;
  let bestVideoArea = 0;
  let bestCanvas = null;
  let bestCanvasArea = 0;
  let pointerLocked = Boolean(document.pointerLockElement);
  let videoCursorHidden = false;
  let videoCursorCss = '';
  let canvasCursorHidden = false;
  let canvasCursorCss = '';

  const computeVideoContentBox = (el, bx, by, bw, bh) => {
    const sw = el.videoWidth || 0;
    const sh = el.videoHeight || 0;
    if (!sw || !sh || bw <= 0 || bh <= 0) {
      return { x: bx, y: by, w: bw, h: bh };
    }
    let fit = 'contain';
    try {
      const style = window.getComputedStyle(el);
      if (style && style.objectFit) fit = String(style.objectFit).toLowerCase();
    } catch (_) {}
    if (fit !== 'contain' && fit !== 'scale-down') {
      return { x: bx, y: by, w: bw, h: bh };
    }
    const videoAspect = sw / sh;
    const boxAspect = bw / bh;
    let cw = bw;
    let ch = bh;
    if (Math.abs(videoAspect - boxAspect) > 0.005) {
      if (boxAspect > videoAspect) {
        ch = bh;
        cw = bh * videoAspect;
      } else {
        cw = bw;
        ch = bw / videoAspect;
      }
    }
    if (fit === 'scale-down' && sw < cw && sh < ch) {
      cw = sw;
      ch = sh;
    }
    return {
      x: bx + (bw - cw) / 2,
      y: by + (bh - ch) / 2,
      w: cw,
      h: ch,
    };
  };

  const scanRoot = (root, ox, oy) => {
    if (!root || !root.querySelectorAll) return;
    for (const el of root.querySelectorAll('video, canvas')) {
      const r = el.getBoundingClientRect();
      const rawX = r.left + ox;
      const rawY = r.top + oy;
      const rawW = r.width;
      const rawH = r.height;
      if (rawW < 200 || rawH < 150) continue;
      const content = el.tagName === 'VIDEO'
        ? computeVideoContentBox(el, rawX, rawY, rawW, rawH)
        : { x: rawX, y: rawY, w: rawW, h: rawH };
      const x = Math.max(0, content.x);
      const y = Math.max(0, content.y);
      const right = Math.min(vw, content.x + content.w);
      const bottom = Math.min(vh, content.y + content.h);
      const w = right - x;
      const h = bottom - y;
      if (w < 200 || h < 150) continue;
      const area = w * h;
      if (el.tagName === 'VIDEO') {
        if (area > bestVideoArea) {
          bestVideoArea = area;
          try {
            const shimHidden = el.hasAttribute('data-lumine2-virtual-lock');
            const vStyle = window.getComputedStyle(el);
            const rawCursor = shimHidden ? String(el.style.cursor || '') : (vStyle ? String(vStyle.cursor || '') : '');
            videoCursorCss = rawCursor;
            videoCursorHidden = !shimHidden && rawCursor.trim().toLowerCase() === 'none';
          } catch (_) {}
          bestVideo = {
            x: Math.round(x), y: Math.round(y),
            w: Math.round(w), h: Math.round(h),
            boxW: Math.round(rawW), boxH: Math.round(rawH),
            srcW: el.videoWidth || Math.round(w),
            srcH: el.videoHeight || Math.round(h),
            tag: 'VIDEO'
          };
        }
      } else if (area > bestCanvasArea) {
        if (el === window.__lumine2GrabCanvas) continue;
        bestCanvasArea = area;
        try {
          const shimHidden = el.hasAttribute('data-lumine2-virtual-lock');
          const cStyle = window.getComputedStyle(el);
          const rawCursor = shimHidden ? String(el.style.cursor || '') : (cStyle ? String(cStyle.cursor || '') : '');
          canvasCursorCss = rawCursor;
          canvasCursorHidden = !shimHidden && rawCursor.trim().toLowerCase() === 'none';
        } catch (_) {}
        bestCanvas = {
          x: Math.round(x), y: Math.round(y),
          w: Math.round(w), h: Math.round(h),
          boxW: Math.round(rawW), boxH: Math.round(rawH),
          srcW: el.width || Math.round(w),
          srcH: el.height || Math.round(h),
          tag: 'CANVAS'
        };
      }
    }
    for (const frame of root.querySelectorAll('iframe')) {
      try {
        const doc = frame.contentDocument;
        if (!doc) continue;
        if (doc.pointerLockElement) pointerLocked = true;
        const fr = frame.getBoundingClientRect();
        scanRoot(doc, ox + fr.left, oy + fr.top);
      } catch (_) {}
    }
  };

  scanRoot(document, 0, 0);
  const target = bestVideo || bestCanvas;
  let targetCursorCss = bestVideo ? videoCursorCss : canvasCursorCss;
  const targetCursorHidden = bestVideo ? videoCursorHidden : canvasCursorHidden;
  if (!targetCursorCss && document.body) {
    try { targetCursorCss = String(window.getComputedStyle(document.body).cursor || ''); } catch (_) {}
  }
  return { vw, vh, ow, oh, dpr, target, pointerLocked: pointerLocked || targetCursorHidden, cursorCss: targetCursorCss };
})()"""

# Fast in-page <video>/<canvas> frame grabber (scales down to <= target size on GPU before JPEG encode).
_JS_GRAB_VIDEO_JPEG = r"""((quality, targetW, targetH) => {
  let bestVideo = null;
  let bestVideoArea = 0;
  let bestCanvas = null;
  let bestCanvasArea = 0;
  const scan = (root) => {
    if (!root || !root.querySelectorAll) return;
    for (const v of root.querySelectorAll('video')) {
      if (v.readyState < 2 || !v.videoWidth || !v.videoHeight) continue;
      const r = v.getBoundingClientRect();
      const area = Math.max(0, r.width) * Math.max(0, r.height);
      if (area > bestVideoArea) {
        bestVideoArea = area;
        bestVideo = v;
      }
    }
    for (const c of root.querySelectorAll('canvas')) {
      if (c === window.__lumine2GrabCanvas) continue;
      if (c.width < 200 || c.height < 150) continue;
      const r = c.getBoundingClientRect();
      if (r.width < 200 || r.height < 150) continue;
      const area = r.width * r.height;
      if (area > bestCanvasArea) {
        bestCanvasArea = area;
        bestCanvas = c;
      }
    }
    for (const f of root.querySelectorAll('iframe')) {
      try { if (f.contentDocument) scan(f.contentDocument); } catch (_) {}
    }
  };
  scan(document);
  const best = bestVideo || bestCanvas;
  if (!best) return { ok: false, reason: 'no_video' };
  const isVideo = best.tagName === 'VIDEO';
  const sw = isVideo ? best.videoWidth : best.width;
  const sh = isVideo ? best.videoHeight : best.height;
  const tw = targetW > 0 ? targetW : 1280;
  const th = targetH > 0 ? targetH : 720;
  const scale = Math.min(1, tw / sw, th / sh);
  let dw = Math.max(2, Math.round(sw * scale));
  let dh = Math.max(2, Math.round(sh * scale));
  if (Math.abs(dw - tw) <= 8 && Math.abs(dh - th) <= 8) {
    dw = tw;
    dh = th;
  }
  let canvas = window.__lumine2GrabCanvas;
  if (!canvas) {
    canvas = document.createElement('canvas');
    window.__lumine2GrabCanvas = canvas;
  }
  if (canvas.width !== dw || canvas.height !== dh) {
    canvas.width = dw;
    canvas.height = dh;
  }
  const ctx = canvas.getContext('2d');
  try {
    ctx.drawImage(best, 0, 0, dw, dh);
    const url = canvas.toDataURL('image/jpeg', quality);
    const idx = url.indexOf(',');
    if (idx < 0) return { ok: false, reason: 'bad_data_url' };
    return { ok: true, data: url.slice(idx + 1), w: dw, h: dh, tag: best.tagName };
  } catch (err) {
    return { ok: false, reason: String(err) };
  }
})"""


@dataclass(frozen=True)
class BrowserCdpConfig:
    """Configuration options for ``BrowserCdpPlatformBackend``."""

    cdp_url: str = DEFAULT_CDP_URL
    target_id: str | None = None
    url_contains: str | None = None
    title_contains: str | None = None
    capture_fps: float = 15.0
    jpeg_quality: int = 85
    crop_to_video: bool = True
    emulate_focus: bool = True
    viewport_mode: str = "emulate"  # "emulate" (setDeviceMetricsOverride) | "window" (setWindowBounds) | "none"
    resize_window: bool = True
    window_width: int | None = None
    window_height: int | None = None
    mouse_scale: float | None = None  # None = auto (scale 1920x1080 -> video CSS size in UI mode)
    draw_virtual_cursor: bool = True  # Composite 2D cursor onto frames (cloud video strips OS cursor)
    ui_move_min_wait: float = 0.20
    ui_move_sync_timeout: float = 0.30
    ui_click_min_wait: float = 0.24
    ui_click_sync_timeout: float = 0.55
    ui_click_pre_delay: float = 0.20  # 200ms settle buffer after cursor move before pressing click in 3D game UI
    ui_click_hover_slices: int = 0
    timeout: float = 4.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "BrowserCdpConfig":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("platform_options.browser must be a JSON object")
        merged = dict(raw)
        nested = merged.get("browser")
        if isinstance(nested, dict):
            merged = {**merged, **nested}

        def _opt_str(val: Any) -> str | None:
            if val is None:
                return None
            s = str(val).strip()
            return s or None

        def _opt_dim(val: Any, name: str) -> int | None:
            if val is None or val == "":
                return None
            iv = int(val)
            if iv < 160 or iv > 3840:
                raise ValueError(f"browser.{name} must be between 160 and 3840")
            return iv

        cdp_url = normalize_cdp_http_url(_opt_str(merged.get("cdp_url")) or DEFAULT_CDP_URL)
        capture_fps = float(merged.get("capture_fps", cls.capture_fps))
        if capture_fps <= 0 or capture_fps > 60:
            raise ValueError("browser.capture_fps must be between 0 and 60")
        jpeg_quality = int(merged.get("jpeg_quality", cls.jpeg_quality))
        if jpeg_quality < 10 or jpeg_quality > 100:
            raise ValueError("browser.jpeg_quality must be between 10 and 100")

        raw_ms = merged.get("mouse_scale", cls.mouse_scale)
        if raw_ms is None or (isinstance(raw_ms, str) and raw_ms.strip().lower() in ("", "auto")):
            mouse_scale: float | None = None
        else:
            mouse_scale = float(raw_ms)
            if mouse_scale <= 0:
                raise ValueError("browser.mouse_scale must be > 0 or 'auto'")

        timeout = float(merged.get("timeout", cls.timeout))
        if timeout <= 0:
            raise ValueError("browser.timeout must be > 0")

        draw_virtual_cursor = bool(merged.get("draw_virtual_cursor", cls.draw_virtual_cursor))
        ui_move_min_wait = max(0.0, float(merged.get("ui_move_min_wait", cls.ui_move_min_wait)))
        ui_move_sync_timeout = max(ui_move_min_wait, float(merged.get("ui_move_sync_timeout", cls.ui_move_sync_timeout)))
        ui_click_min_wait = max(0.0, float(merged.get("ui_click_min_wait", cls.ui_click_min_wait)))
        ui_click_sync_timeout = max(ui_click_min_wait, float(merged.get("ui_click_sync_timeout", cls.ui_click_sync_timeout)))
        ui_click_pre_delay = max(0.0, min(1.0, float(merged.get("ui_click_pre_delay", cls.ui_click_pre_delay))))
        ui_click_hover_slices = max(0, min(2, int(merged.get("ui_click_hover_slices", cls.ui_click_hover_slices))))

        resize_window = bool(merged.get("resize_window", cls.resize_window))
        raw_vmode = merged.get("viewport_mode")
        if raw_vmode is None:
            viewport_mode = "none" if not resize_window else cls.viewport_mode
        else:
            viewport_mode = str(raw_vmode).strip().lower()
            if viewport_mode not in ("emulate", "window", "none"):
                raise ValueError("browser.viewport_mode must be 'emulate', 'window', or 'none'")

        return cls(
            cdp_url=cdp_url,
            target_id=_opt_str(merged.get("target_id")),
            url_contains=_opt_str(merged.get("url_contains")),
            title_contains=_opt_str(merged.get("title_contains")),
            capture_fps=capture_fps,
            jpeg_quality=jpeg_quality,
            crop_to_video=bool(merged.get("crop_to_video", cls.crop_to_video)),
            emulate_focus=bool(merged.get("emulate_focus", cls.emulate_focus)),
            viewport_mode=viewport_mode,
            resize_window=resize_window,
            window_width=_opt_dim(merged.get("window_width"), "window_width"),
            window_height=_opt_dim(merged.get("window_height"), "window_height"),
            mouse_scale=mouse_scale,
            draw_virtual_cursor=draw_virtual_cursor,
            ui_move_min_wait=ui_move_min_wait,
            ui_move_sync_timeout=ui_move_sync_timeout,
            ui_click_min_wait=ui_click_min_wait,
            ui_click_sync_timeout=ui_click_sync_timeout,
            ui_click_pre_delay=ui_click_pre_delay,
            ui_click_hover_slices=ui_click_hover_slices,
            timeout=timeout,
        )


def decode_jpeg_base64_to_bgr(b64_data: str) -> np.ndarray | None:
    """Decode base64-encoded JPEG/PNG image bytes into a BGR OpenCV ndarray."""
    if not b64_data:
        return None
    raw = base64.b64decode(b64_data)
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


_CSS_CURSOR_URL_RE = re.compile(
    r'url\(\s*["\']?data:image/[^;,\s]+;base64,([A-Za-z0-9+/=\s]+)["\']?\s*\)(?:\s+(\d+)\s+(\d+))?',
    re.IGNORECASE,
)


def _build_default_cursor_bgra() -> tuple[np.ndarray, int, int]:
    """Build a crisp Windows-style white arrow cursor with dark outline (BGRA + hotspot)."""
    sprite = np.zeros((32, 32, 4), dtype=np.uint8)
    # Classic pointer polygon with tip at (2, 2).
    poly = np.array(
        [
            [2, 2],
            [2, 24],
            [7, 19],
            [11, 27],
            [14, 25],
            [10, 17],
            [17, 17],
        ],
        dtype=np.int32,
    )
    # Dark outer border for visibility on bright UIs.
    cv2.polylines(sprite, [poly], True, (18, 18, 18, 255), thickness=3, lineType=cv2.LINE_AA)
    # Crisp white fill for visibility on dark UIs.
    cv2.fillPoly(sprite, [poly], (252, 252, 252, 255), lineType=cv2.LINE_AA)
    # Thin dark inner edge sharpening.
    cv2.polylines(sprite, [poly], True, (24, 24, 24, 255), thickness=1, lineType=cv2.LINE_AA)
    return sprite, 2, 2


def _decode_ico_or_cur_bytes(raw: bytes) -> tuple[np.ndarray, int | None, int | None] | None:
    """Decode a Windows ICO/CUR container (embedded PNG or 32-bit BGRA DIB) without Pillow."""
    if len(raw) < 22:
        return None
    reserved, img_type, count = struct.unpack_from("<HHH", raw, 0)
    if reserved != 0 or img_type not in (1, 2) or count <= 0:
        return None
    best: tuple[int, np.ndarray, int | None, int | None] | None = None
    for idx in range(min(count, 16)):
        off = 6 + idx * 16
        if off + 16 > len(raw):
            break
        ew, eh, _, _, p1, p2, size, data_off = struct.unpack_from("<BBBBHHII", raw, off)
        if data_off + size > len(raw) or size <= 0:
            continue
        blob = raw[data_off : data_off + size]
        hx = int(p1) if img_type == 2 else None
        hy = int(p2) if img_type == 2 else None
        img: np.ndarray | None = None
        if blob.startswith(b"\x89PNG\r\n\x1a\n"):
            decoded = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is not None and decoded.ndim == 3:
                if decoded.shape[2] == 3:
                    alpha = np.full(decoded.shape[:2] + (1,), 255, dtype=np.uint8)
                    img = np.concatenate([decoded, alpha], axis=2)
                elif decoded.shape[2] == 4:
                    img = decoded
        elif len(blob) >= 40:
            hdr_size, bmp_w, bmp_h, _, bpp = struct.unpack_from("<IiiHH", blob, 0)
            w = abs(bmp_w) or (ew or 256)
            h = (abs(bmp_h) // 2) or (eh or 256)
            if hdr_size >= 40 and bpp == 32 and hdr_size + w * h * 4 <= len(blob):
                pix = np.frombuffer(blob, dtype=np.uint8, count=w * h * 4, offset=hdr_size).reshape((h, w, 4))
                img = np.flipud(pix).copy() if bmp_h > 0 else pix.copy()
        if img is not None:
            area = int(img.shape[0]) * int(img.shape[1])
            if best is None or area > best[0]:
                best = (area, img, hx, hy)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _parse_css_cursor_bgra(cursor_css: str) -> tuple[np.ndarray, int, int] | None:
    """Extract and decode a ``url(data:image/...;base64,...) [hx hy]`` CSS cursor to BGRA."""
    if not cursor_css or "data:image/" not in cursor_css.lower():
        return None
    match = _CSS_CURSOR_URL_RE.search(cursor_css)
    if match is None:
        return None
    b64_payload = re.sub(r"\s+", "", match.group(1))
    css_hx = int(match.group(2)) if match.group(2) is not None else None
    css_hy = int(match.group(3)) if match.group(3) is not None else None
    try:
        raw = base64.b64decode(b64_payload)
    except Exception:
        return None
    if not raw:
        return None

    img: np.ndarray | None = None
    emb_hx: int | None = None
    emb_hy: int | None = None

    # Many cloud-gaming SDKs (e.g. Tencent Welink) label raw PNG bytes as image/x-icon.
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is not None and decoded.ndim == 3 and decoded.shape[0] >= 4 and decoded.shape[1] >= 4:
        if decoded.shape[2] == 4:
            img = decoded
        elif decoded.shape[2] == 3:
            alpha = np.full(decoded.shape[:2] + (1,), 255, dtype=np.uint8)
            img = np.concatenate([decoded, alpha], axis=2)
    else:
        ico = _decode_ico_or_cur_bytes(raw)
        if ico is not None:
            img, emb_hx, emb_hy = ico

    if img is None:
        return None
    # Reject invisible / completely transparent cursor images so fallback arrow is used.
    if int(np.count_nonzero(img[:, :, 3] > 20)) < 8:
        return None
    hot_x = css_hx if css_hx is not None else (emb_hx if emb_hx is not None else 0)
    hot_y = css_hy if css_hy is not None else (emb_hy if emb_hy is not None else 0)
    hot_x = max(0, min(img.shape[1] - 1, hot_x))
    hot_y = max(0, min(img.shape[0] - 1, hot_y))
    return img, hot_x, hot_y


def _overlay_cursor_bgra(
    frame_bgr: np.ndarray,
    sprite_bgra: np.ndarray,
    x: int,
    y: int,
    hot_x: int = 0,
    hot_y: int = 0,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Alpha-blend a BGRA cursor sprite onto a copy of ``frame_bgr`` at ``(x, y)``."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return frame_bgr
    sh, sw = sprite_bgra.shape[:2]
    if sh <= 0 or sw <= 0:
        return frame_bgr
    if abs(scale - 1.0) > 0.08:
        nw = max(8, int(round(sw * scale)))
        nh = max(8, int(round(sh * scale)))
        sprite = cv2.resize(sprite_bgra, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        hx = int(round(hot_x * (nw / float(sw))))
        hy = int(round(hot_y * (nh / float(sh))))
    else:
        sprite = sprite_bgra
        nw, nh = sw, sh
        hx, hy = hot_x, hot_y

    fh, fw = frame_bgr.shape[:2]
    dst_x0 = int(x) - hx
    dst_y0 = int(y) - hy
    dst_x1 = dst_x0 + nw
    dst_y1 = dst_y0 + nh

    clip_x0 = max(0, dst_x0)
    clip_y0 = max(0, dst_y0)
    clip_x1 = min(fw, dst_x1)
    clip_y1 = min(fh, dst_y1)
    if clip_x1 <= clip_x0 or clip_y1 <= clip_y0:
        return frame_bgr

    src_x0 = clip_x0 - dst_x0
    src_y0 = clip_y0 - dst_y0
    src_x1 = src_x0 + (clip_x1 - clip_x0)
    src_y1 = src_y0 + (clip_y1 - clip_y0)

    out = frame_bgr.copy()
    roi = out[clip_y0:clip_y1, clip_x0:clip_x1]
    patch = sprite[src_y0:src_y1, src_x0:src_x1]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    blended = roi.astype(np.float32) * (1.0 - alpha) + patch[:, :, :3].astype(np.float32) * alpha
    out[clip_y0:clip_y1, clip_x0:clip_x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


class CdpInputActuator(InputActuator):
    """Translates Lumine 2 canonical key/mouse commands into trusted CDP Input events."""

    def __init__(
        self,
        get_client: Callable[[], CdpClient],
        *,
        mouse_scale: float | None = None,
        timeout: float = 3.0,
        on_timeout_recover: Callable[[CdpClient | None], CdpClient | None] | None = None,
    ) -> None:
        self._get_client = get_client
        self._mouse_scale = float(mouse_scale) if mouse_scale is not None else None
        self._timeout = float(timeout)
        self._on_timeout_recover = on_timeout_recover
        self._consecutive_timeouts: int = 0
        self._stop_event: threading.Event | None = None
        self._lock = threading.Lock()
        self._pressed_keys: set[str] = set()
        self._pressed_buttons: set[str] = set()
        # Current CSS-pixel surface bounds (x, y, w, h) of the cloud-game video/viewport.
        self._surface_rect: tuple[int, int, int, int] = (0, 0, 1280, 720)
        self._cursor_x: float = 640.0
        self._cursor_y: float = 360.0
        self._pointer_locked: bool = False

    def ui_mouse_scales(self) -> tuple[float, float]:
        """Return active (scale_x, scale_y) converting 1920x1080 model deltas to CSS pixels."""
        with self._lock:
            _, _, sw, sh = self._surface_rect
        if self._mouse_scale is not None:
            return (self._mouse_scale, self._mouse_scale)
        ref_w, ref_h = REFERENCE_MOUSE_SIZE
        return (sw / float(ref_w), sh / float(ref_h))

    @property
    def pointer_locked(self) -> bool:
        with self._lock:
            return self._pointer_locked

    @property
    def cursor_pos(self) -> tuple[float, float]:
        with self._lock:
            return (self._cursor_x, self._cursor_y)

    def cursor_state(self) -> tuple[tuple[int, int, int, int], tuple[float, float], bool]:
        """Atomically snapshot ``(surface_rect, (cursor_x, cursor_y), pointer_locked)``."""
        with self._lock:
            return (self._surface_rect, (self._cursor_x, self._cursor_y), self._pointer_locked)

    def update_surface(
        self,
        rect: tuple[int, int, int, int],
        *,
        pointer_locked: bool = False,
        recenter: bool = False,
    ) -> None:
        x, y, w, h = rect
        w = max(1, int(w))
        h = max(1, int(h))
        with self._lock:
            self._surface_rect = (int(x), int(y), w, h)
            self._pointer_locked = bool(pointer_locked)
            if recenter:
                self._cursor_x = x + w / 2.0
                self._cursor_y = y + h / 2.0
            else:
                self._cursor_x = max(x + 1.0, min(x + w - 1.0, self._cursor_x))
                self._cursor_y = max(y + 1.0, min(y + h - 1.0, self._cursor_y))

    def _modifiers_locked(self) -> int:
        mask = 0
        for key in self._pressed_keys:
            mask |= _MODIFIER_KEY_BITS.get(key, 0)
        return mask

    def _buttons_locked(self) -> int:
        mask = 0
        for btn in self._pressed_buttons:
            entry = _BUTTON_MAP.get(btn)
            if entry is not None:
                mask |= entry[1]
        return mask

    def center_cursor(self) -> bool:
        with self._lock:
            x, y, w, h = self._surface_rect
            self._cursor_x = x + w / 2.0
            self._cursor_y = y + h / 2.0
            cx, cy = self._cursor_x, self._cursor_y
            nudge_x = max(x + 1.0, cx - 1.0)
            mods = self._modifiers_locked()
            btns = self._buttons_locked()
        # Send a 1px nudge then exact center so cloud-gaming clients always emit a
        # real mousemove change and synchronize the remote cursor to the center.
        for px in (nudge_x, cx):
            self._send_input(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": round(px, 2),
                    "y": round(cy, 2),
                    "modifiers": mods,
                    "buttons": btns,
                    "pointerType": "mouse",
                },
            )
        return True

    def _resolve_client(self, *, allow_abort: bool = True) -> CdpClient:
        try:
            return self._get_client(allow_abort=allow_abort)
        except TypeError:
            return self._get_client()

    def _send(
        self,
        client: CdpClient,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        allow_abort: bool = True,
    ) -> dict[str, Any]:
        eff_timeout = self._timeout if timeout is None else timeout
        if allow_abort and self._stop_event is not None:
            return client.send(method, params, timeout=eff_timeout, abort_event=self._stop_event)
        return client.send(method, params, timeout=eff_timeout)

    def _send_input(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
        allow_abort: bool = True,
    ) -> dict[str, Any]:
        """Dispatch a CDP Input command with automatic WebSocket recovery on transient timeouts."""
        eff_timeout = self._timeout if timeout is None else timeout
        can_recover = bool(allow_abort and self._on_timeout_recover is not None)
        first_timeout = min(eff_timeout, 2.0) if (can_recover and timeout is None) else eff_timeout
        client = self._resolve_client(allow_abort=allow_abort)
        try:
            res = self._send(client, method, params, timeout=first_timeout, allow_abort=allow_abort)
            self._consecutive_timeouts = 0
            return res
        except CdpTimeoutError as exc:
            if not can_recover:
                raise
            print(
                f"[BrowserCDP] {method} timed out after {first_timeout:g}s; "
                "reconnecting CDP session to clear stalled input queue...",
                flush=True,
            )
            recovered = self._on_timeout_recover(client)
            if recovered is not None:
                try:
                    res = self._send(recovered, method, params, timeout=eff_timeout, allow_abort=allow_abort)
                    self._consecutive_timeouts = 0
                    return res
                except CdpTimeoutError as retry_exc:
                    exc = retry_exc
            self._consecutive_timeouts += 1
            if self._consecutive_timeouts < 3:
                print(
                    f"[BrowserCDP] Warning: {method} still timed out after recovery "
                    f"({self._consecutive_timeouts}/3); skipping stalled input slice.",
                    flush=True,
                )
                return {}
            raise exc
        except CdpError:
            if not can_recover:
                raise
            # A concurrent capture/input timeout may have just replaced the WebSocket.
            fresh = self._resolve_client(allow_abort=allow_abort)
            if fresh is not client and fresh.connected:
                res = self._send(fresh, method, params, timeout=eff_timeout, allow_abort=allow_abort)
                self._consecutive_timeouts = 0
                return res
            raise

    def set_key(self, key: str, pressed: bool, *, timeout: float | None = None, allow_abort: bool = True) -> bool:
        norm = key.strip().lower()
        spec = CDP_KEY_SPECS.get(norm)
        if spec is None:
            return False
        dom_key, dom_code, vk, location, text = spec
        with self._lock:
            if pressed:
                self._pressed_keys.add(norm)
            else:
                self._pressed_keys.discard(norm)
            mods = self._modifiers_locked()

        params: dict[str, Any] = {
            "type": ("keyDown" if text else "rawKeyDown") if pressed else "keyUp",
            "key": dom_key,
            "code": dom_code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
            "modifiers": mods,
            "location": location,
        }
        if pressed and text and not (mods & (_CDP_MOD_CTRL | _CDP_MOD_ALT | _CDP_MOD_META)):
            params["text"] = text
            params["unmodifiedText"] = text
        self._send_input("Input.dispatchKeyEvent", params, timeout=timeout, allow_abort=allow_abort)
        return True

    def set_mouse_button(self, button: str, pressed: bool, *, timeout: float | None = None, allow_abort: bool = True) -> bool:
        norm = button.strip().lower()
        entry = _BUTTON_MAP.get(norm)
        if entry is None:
            return False
        cdp_button, _ = entry
        with self._lock:
            if pressed:
                self._pressed_buttons.add(norm)
            else:
                self._pressed_buttons.discard(norm)
            cx, cy = self._cursor_x, self._cursor_y
            mods = self._modifiers_locked()
            btns = self._buttons_locked()

        self._send_input(
            "Input.dispatchMouseEvent",
            {
                "type": "mousePressed" if pressed else "mouseReleased",
                "x": round(cx, 2),
                "y": round(cy, 2),
                "button": cdp_button,
                "buttons": btns,
                "clickCount": 1,
                "modifiers": mods,
                "pointerType": "mouse",
            },
            timeout=timeout,
            allow_abort=allow_abort,
        )
        return True

    def _dispatch_mouse_moved(
        self,
        client: CdpClient | None,
        x: float,
        y: float,
        mods: int,
        btns: int,
    ) -> None:
        self._send_input(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseMoved",
                "x": round(x, 2),
                "y": round(y, 2),
                "modifiers": mods,
                "buttons": btns,
                "pointerType": "mouse",
            },
        )

    def _silent_recenter(
        self,
        client: CdpClient | None,
        center_x: float,
        center_y: float,
        mods: int,
        btns: int,
    ) -> None:
        """Reset Chrome's internal mouse anchor to center without exposing the jump to the game."""
        cur = self._resolve_client(allow_abort=True)
        self._send(
            cur,
            "Runtime.evaluate",
            {"expression": "window.__lumine2MouseShim && window.__lumine2MouseShim.suppress(true)"},
            timeout=min(1.5, self._timeout),
        )
        try:
            self._dispatch_mouse_moved(cur, center_x, center_y, mods, btns)
        finally:
            try:
                cur_after = self._resolve_client(allow_abort=False)
                self._send(
                    cur_after,
                    "Runtime.evaluate",
                    {"expression": "window.__lumine2MouseShim && window.__lumine2MouseShim.suppress(false)"},
                    timeout=0.4,
                    allow_abort=False,
                )
            except Exception:
                pass

    def move_mouse(self, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 0:
            return True
        ref_w, ref_h = REFERENCE_MOUSE_SIZE
        client = self._get_client()
        with self._lock:
            sx, sy, sw, sh = self._surface_rect
            pointer_locked = self._pointer_locked
            mods = self._modifiers_locked()
            btns = self._buttons_locked()

            if pointer_locked:
                # 3D camera mode: infinite 360-degree relative turning with capture-phase silent recenter.
                cam_scale = self._mouse_scale if self._mouse_scale is not None else 1.0
                sdx = float(dx) * cam_scale
                sdy = float(dy) * cam_scale
                margin_x = min(64.0, sw * 0.15)
                margin_y = min(48.0, sh * 0.15)
                safe_min_x = sx + margin_x
                safe_max_x = sx + max(margin_x + 4.0, sw - margin_x)
                safe_min_y = sy + margin_y
                safe_max_y = sy + max(margin_y + 4.0, sh - margin_y)
                center_x = sx + sw / 2.0
                center_y = sy + sh / 2.0
                max_step_x = max(24.0, (safe_max_x - safe_min_x) * 0.45)
                max_step_y = max(24.0, (safe_max_y - safe_min_y) * 0.45)
                n_steps = max(
                    1,
                    int(abs(sdx) / max_step_x) + (1 if abs(sdx) > max_step_x else 0),
                    int(abs(sdy) / max_step_y) + (1 if abs(sdy) > max_step_y else 0),
                )
                step_x = sdx / n_steps
                step_y = sdy / n_steps
                cur_x, cur_y = self._cursor_x, self._cursor_y

                ops: list[tuple[bool, float, float]] = []
                for _ in range(n_steps):
                    nxt_x = cur_x + step_x
                    nxt_y = cur_y + step_y
                    if (
                        nxt_x < safe_min_x
                        or nxt_x > safe_max_x
                        or nxt_y < safe_min_y
                        or nxt_y > safe_max_y
                    ):
                        ops.append((True, center_x, center_y))
                        cur_x, cur_y = center_x, center_y
                        nxt_x = max(safe_min_x, min(safe_max_x, cur_x + step_x))
                        nxt_y = max(safe_min_y, min(safe_max_y, cur_y + step_y))
                    ops.append((False, nxt_x, nxt_y))
                    cur_x, cur_y = nxt_x, nxt_y
                self._cursor_x, self._cursor_y = cur_x, cur_y
            else:
                # Free-cursor UI mode: scale 1920x1080 reference deltas proportionally
                # to the actual rendered <video> CSS surface size (or explicit mouse_scale).
                min_x, max_x = sx + 2.0, sx + max(3.0, sw - 2.0)
                min_y, max_y = sy + 2.0, sy + max(3.0, sh - 2.0)
                if self._mouse_scale is not None:
                    scale_x = scale_y = self._mouse_scale
                else:
                    scale_x = sw / float(ref_w)
                    scale_y = sh / float(ref_h)
                sdx = float(dx) * scale_x
                sdy = float(dy) * scale_y
                self._cursor_x = max(min_x, min(max_x, self._cursor_x + sdx))
                self._cursor_y = max(min_y, min(max_y, self._cursor_y + sdy))
                ops = [(False, self._cursor_x, self._cursor_y)]

        for is_recenter, tx, ty in ops:
            if self._stop_event is not None and self._stop_event.is_set():
                raise KeyboardInterrupt
            if is_recenter:
                self._silent_recenter(client, tx, ty, mods, btns)
            else:
                self._dispatch_mouse_moved(client, tx, ty, mods, btns)
        return True

    def scroll(self, clicks: int) -> bool:
        if clicks == 0:
            return True
        with self._lock:
            cx, cy = self._cursor_x, self._cursor_y
            mods = self._modifiers_locked()
        # Lumine 2 convention: positive clicks = scroll up; DOM deltaY < 0 = scroll up.
        self._send_input(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseWheel",
                "x": round(cx, 2),
                "y": round(cy, 2),
                "deltaX": 0,
                "deltaY": int(-clicks * 120),
                "modifiers": mods,
                "pointerType": "mouse",
            },
        )
        return True

    def release_all(self, active_keys: set[str]) -> bool:
        with self._lock:
            held_keys = list(self._pressed_keys)
            held_buttons = list(self._pressed_buttons)
            self._pressed_keys.clear()
            self._pressed_buttons.clear()
        active_keys.clear()
        if not held_keys and not held_buttons:
            return True
        # Use a short bounded timeout during shutdown/cleanup so a stalled tab never stacks 4s waits.
        shutting_down = bool(self._stop_event is not None and self._stop_event.is_set())
        rel_timeout = 0.4 if shutting_down else min(1.0, self._timeout)
        ok = True
        for btn in held_buttons:
            try:
                self.set_mouse_button(btn, False, timeout=rel_timeout, allow_abort=False)
            except Exception:
                ok = False
                if shutting_down:
                    return False
        for key in held_keys:
            try:
                self.set_key(key, False, timeout=rel_timeout, allow_abort=False)
            except Exception:
                ok = False
                if shutting_down:
                    return False
        return ok


class _CdpCaptureHandle(CaptureHandle):
    """Background polling capture thread pulling frames from Chrome/Edge via CDP."""

    def __init__(
        self,
        grab_frame: Callable[[], np.ndarray | None],
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        fps: float = 10.0,
        pause_event: threading.Event | None = None,
        suspend_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
        recover_fn: Callable[[], Any] | None = None,
    ) -> None:
        self._grab_frame = grab_frame
        self._on_frame = on_frame
        self._on_error = on_error
        self._on_closed = on_closed
        self._interval = 1.0 / max(1.0, float(fps))
        self._pause_event = pause_event
        self._suspend_event = suspend_event
        self._external_stop = stop_event
        self._recover_fn = recover_fn
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="browser-cdp-capture", daemon=True)
        self._thread.start()

    def _is_stopped(self) -> bool:
        return self._stop_event.is_set() or bool(self._external_stop is not None and self._external_stop.is_set())

    def _is_capture_paused(self) -> bool:
        return bool(
            (self._pause_event is not None and self._pause_event.is_set())
            or (self._suspend_event is not None and self._suspend_event.is_set())
        )

    def _run(self) -> None:
        consecutive_cdp_errors = 0
        try:
            while not self._is_stopped():
                started = time.monotonic()
                if not self._is_capture_paused():
                    try:
                        frame = self._grab_frame()
                    except CdpError as exc:
                        if self._is_stopped():
                            break
                        consecutive_cdp_errors += 1
                        if consecutive_cdp_errors <= 3 and self._recover_fn is not None:
                            try:
                                self._recover_fn()
                            except KeyboardInterrupt:
                                break
                            except Exception:
                                pass
                            self._stop_event.wait(0.05)
                            continue
                        raise exc
                    consecutive_cdp_errors = 0
                    if frame is not None and not self._is_stopped() and not self._is_capture_paused():
                        self._on_frame(frame)
                remaining = self._interval - (time.monotonic() - started)
                if remaining > 0 and not self._is_stopped():
                    self._stop_event.wait(min(0.02, remaining) if self._external_stop is not None else remaining)
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            if not self._is_stopped():
                self._on_error(exc)
        finally:
            self._on_closed()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


class BrowserCdpPlatformBackend(PlatformBackend):
    """Chrome / Edge CDP platform backend for background web cloud gaming."""

    _CAPABILITIES = PlatformCapabilities(
        name="browser",
        display_name="Browser (CDP Cloud Gaming)",
        input_methods=("cdp",),
        capture_methods=("cdp_video", "cdp_screenshot"),
        default_input_method="cdp",
        default_capture_method="cdp_video",
        requires_process_name_for=frozenset(),
        supports_window_crop=False,
        supports_user_takeover_guard=False,
        supports_global_hotkey=(sys.platform == "win32"),
        supports_privilege_check=False,
    )

    def __init__(
        self,
        config: BackendConfig,
        *,
        client: CdpClient | None = None,
        discover_fn: Callable[..., list[CdpTarget]] = discover_cdp_targets,
        client_factory: Callable[[str], CdpClient] | None = None,
    ) -> None:
        self.cdp_config = BrowserCdpConfig.from_dict(config.options)
        if config.mouse_scale is not None:
            self.cdp_config = BrowserCdpConfig(
                **{**self.cdp_config.__dict__, "mouse_scale": float(config.mouse_scale)}
            )
        self._discover_fn = discover_fn
        self._client_factory = client_factory or (
            lambda ws_url: CdpClient(ws_url, connect_timeout=self.cdp_config.timeout)
        )
        self._client: CdpClient | None = client
        self._connect_lock = threading.Lock()
        self._attached_tab: CdpTarget | None = None
        self._inner_size: tuple[int, int] = (1280, 720)
        self._outer_size: tuple[int, int] = (1296, 808)
        self._viewport_rect: tuple[int, int, int, int] = (0, 0, 1280, 720)
        self._video_box_size: tuple[int, int] | None = None
        self._video_src_size: tuple[int, int] | None = None
        self._chrome_overhead: tuple[int, int] = (16, 88)
        self._dpr: float = 1.0
        self._last_probe_monotonic = 0.0
        self._video_grab_fallback_logged = False
        self._pause_event: threading.Event | None = None
        self._capture_suspended = threading.Event()
        self._stop_event: threading.Event | None = None
        self._settle_delay: float = 0.10
        self._viewport_settle_timeout: float = 1.8
        self._recovery_delays: tuple[float, ...] = (0.5, 1.5, 3.0)
        self._metrics_overridden: bool = False
        self._emulated_metrics_params: dict[str, Any] | None = None
        self._new_doc_script_id: str | None = None
        self._prev_pointer_locked: bool | None = None
        self._cursor_lock = threading.Lock()
        self._cursor_css_cached: str = ""
        self._cursor_sprite_cached: tuple[np.ndarray, int, int] | None = None
        self._default_cursor_sprite: tuple[np.ndarray, int, int] | None = None
        super().__init__(config)

    def bind_stop_event(self, stop_event: threading.Event | None) -> None:
        """Bind session stop_event so any in-flight CDP call aborts immediately on Stop."""
        self._stop_event = stop_event
        if hasattr(self, "actuator") and self.actuator is not None:
            self.actuator._stop_event = stop_event

    def _resolve_client(self, *, allow_abort: bool = True) -> CdpClient:
        try:
            return self._get_client(allow_abort=allow_abort)
        except TypeError:
            return self._get_client()

    def _send(
        self,
        client: CdpClient,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        allow_abort: bool = True,
    ) -> dict[str, Any]:
        eff_timeout = self.cdp_config.timeout if timeout is None else timeout
        if allow_abort and self._stop_event is not None:
            return client.send(method, params, timeout=eff_timeout, abort_event=self._stop_event)
        return client.send(method, params, timeout=eff_timeout)

    @classmethod
    def capabilities(cls) -> PlatformCapabilities:
        return cls._CAPABILITIES

    @classmethod
    def validate_config(
        cls,
        config: BackendConfig,
        *,
        game_name: str | None = None,
    ) -> None:
        super().validate_config(config, game_name=game_name)
        BrowserCdpConfig.from_dict(config.options)

    def _sleep_settle(self) -> None:
        if self._settle_delay <= 0:
            return
        if self._stop_event is not None:
            if self._stop_event.wait(self._settle_delay):
                raise KeyboardInterrupt
        else:
            time.sleep(self._settle_delay)

    def _ensure_connected(self, *, allow_abort: bool = True) -> CdpClient:
        if allow_abort and self._stop_event is not None and self._stop_event.is_set():
            raise KeyboardInterrupt
        with self._connect_lock:
            if allow_abort and self._stop_event is not None and self._stop_event.is_set():
                raise KeyboardInterrupt
            if self._client is not None and self._client.connected:
                return self._client
            if not allow_abort:
                raise CdpError("CDP client is not connected")
            if self._client is not None:
                self._client.connect()
                return self._client
            targets = self._discover_fn(
                self.cdp_config.cdp_url,
                timeout=self.cdp_config.timeout,
            )
            tab = select_cdp_target(
                targets,
                target_id=self.cdp_config.target_id,
                url_contains=self.cdp_config.url_contains,
                title_contains=self.cdp_config.title_contains,
            )
            self._attached_tab = tab
            client = self._client_factory(tab.ws_url)
            client.connect()
            self._client = client
            return client

    def _recover_from_timeout(self, failed_client: CdpClient | None = None) -> CdpClient | None:
        """Reconnect the CDP WebSocket after a timeout to clear a wedged Chromium InputHandler."""
        if self._stop_event is not None and self._stop_event.is_set():
            raise KeyboardInterrupt
        with self._connect_lock:
            if self._stop_event is not None and self._stop_event.is_set():
                raise KeyboardInterrupt
            # Another thread already replaced the wedged client with a fresh connected one.
            if self._client is not None and self._client is not failed_client and self._client.connected:
                return self._client
            # Injected/mock clients without an attached tab ws_url cannot be re-dialed.
            if self._attached_tab is None:
                return self._client
            old_client = self._client
            self._client = None
            if old_client is not None:
                try:
                    old_client.close()
                except Exception:
                    pass
            ws_url = self._attached_tab.ws_url
            try:
                client = self._client_factory(ws_url)
                client.connect()
            except Exception:
                targets = self._discover_fn(
                    self.cdp_config.cdp_url,
                    timeout=min(2.0, self.cdp_config.timeout),
                )
                tab = select_cdp_target(
                    targets,
                    target_id=self._attached_tab.target_id or self.cdp_config.target_id,
                    url_contains=self.cdp_config.url_contains,
                    title_contains=self.cdp_config.title_contains,
                )
                self._attached_tab = tab
                client = self._client_factory(tab.ws_url)
                client.connect()
            self._client = client

        restore_timeout = min(1.5, self.cdp_config.timeout)
        try:
            self._send(client, "Page.enable", timeout=restore_timeout)
        except Exception:
            pass
        if self.cdp_config.emulate_focus:
            try:
                self._send(
                    client,
                    "Emulation.setFocusEmulationEnabled",
                    {"enabled": True},
                    timeout=restore_timeout,
                )
            except Exception:
                pass
        if self._metrics_overridden and self._emulated_metrics_params is not None:
            try:
                self._send(
                    client,
                    "Emulation.setDeviceMetricsOverride",
                    dict(self._emulated_metrics_params),
                    timeout=restore_timeout,
                )
            except Exception:
                pass
        try:
            self._send(
                client,
                "Runtime.evaluate",
                {"expression": _JS_INSTALL_3D_MOUSE_SHIM, "returnByValue": True},
                timeout=restore_timeout,
            )
        except Exception:
            pass
        print("[BrowserCDP] Reconnected CDP WebSocket after command timeout.", flush=True)
        return client

    def _is_recoverable_error(self, exc: BaseException) -> bool:
        if isinstance(exc, KeyboardInterrupt):
            return False
        if isinstance(exc, (CdpError, TimeoutError, OSError, EOFError)):
            return True
        if isinstance(exc, RuntimeError):
            msg = str(exc)
            return any(
                token in msg
                for token in (
                    "Screen capture",
                    "No fresh screenshot",
                    "CDP",
                    "Input ",
                )
            )
        return False

    def _wait_recovery_delay(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._stop_event is not None:
            if self._stop_event.wait(seconds):
                raise KeyboardInterrupt
        else:
            time.sleep(seconds)

    def recover_from_error(
        self,
        exc: BaseException,
        target: TargetInfo | None,
        env: Any,
    ) -> bool:
        """Reconnect CDP session with bounded backoff and verify tab health before resuming."""
        if not self._is_recoverable_error(exc):
            return False
        if self._stop_event is not None and self._stop_event.is_set():
            raise KeyboardInterrupt
        delays = self._recovery_delays or (0.0,)
        for idx, delay in enumerate(delays, start=1):
            if self._stop_event is not None and self._stop_event.is_set():
                raise KeyboardInterrupt
            if delay > 0:
                print(
                    f"[BrowserCDP] Attempting automatic recovery ({idx}/{len(delays)}) in {delay:g}s after: {exc}",
                    flush=True,
                )
                self._wait_recovery_delay(delay)
            try:
                client = self._recover_from_timeout(self._client)
                if client is None or not client.connected:
                    continue
                # Verify renderer responsiveness with a lightweight evaluate + viewport probe.
                self._send(
                    client,
                    "Runtime.evaluate",
                    {"expression": "1", "returnByValue": True},
                    timeout=min(1.5, self.cdp_config.timeout),
                )
                self._probe_viewport(recenter=False)
                if hasattr(self, "actuator") and self.actuator is not None:
                    self.actuator._consecutive_timeouts = 0
                print(f"[BrowserCDP] Automatic recovery succeeded (attempt {idx}/{len(delays)}).", flush=True)
                return True
            except KeyboardInterrupt:
                raise
            except Exception as rec_exc:
                print(
                    f"[BrowserCDP] Recovery attempt {idx}/{len(delays)} failed: {rec_exc}",
                    flush=True,
                )
        return False

    def create_input_actuator(self) -> CdpInputActuator:
        return CdpInputActuator(
            self._ensure_connected,
            mouse_scale=self.cdp_config.mouse_scale,
            timeout=self.cdp_config.timeout,
            on_timeout_recover=self._recover_from_timeout,
        )

    def _target_viewport_size(self) -> tuple[int, int]:
        """Resolve desired inner viewport (width, height) from browser config or Lumine 2 frame_size."""
        if self.cdp_config.window_width and self.cdp_config.window_height:
            return (int(self.cdp_config.window_width), int(self.cdp_config.window_height))
        from lumine2_client.model.inference import get_target_frame_size

        frame_size = get_target_frame_size()
        base_w, base_h = frame_size if frame_size is not None else (1280, 720)
        return (
            int(self.cdp_config.window_width or base_w),
            int(self.cdp_config.window_height or base_h),
        )

    def _probe_viewport(self, *, recenter: bool = False) -> tuple[int, int, int, int]:
        client = self._ensure_connected()
        try:
            res = self._send(
                client,
                "Runtime.evaluate",
                {"expression": _JS_PROBE_VIEWPORT, "returnByValue": True},
            )
            val = (res.get("result") or {}).get("value")
        except Exception:
            val = None

        if isinstance(val, dict):
            vw = max(1, int(val.get("vw") or 1280))
            vh = max(1, int(val.get("vh") or 720))
            self._inner_size = (vw, vh)
            ow = int(val.get("ow") or vw)
            oh = int(val.get("oh") or vh)
            self._outer_size = (max(vw, ow), max(vh, oh))
            if ow >= vw and oh >= vh:
                self._chrome_overhead = (max(0, ow - vw), max(0, oh - vh))
            dpr = float(val.get("dpr") or 1.0)
            if dpr > 0:
                self._dpr = dpr
            target = val.get("target")
            pointer_locked = bool(val.get("pointerLocked", False))
            cursor_css = str(val.get("cursorCss") or "")
            if cursor_css:
                self._update_cursor_sprite(cursor_css)
            if self.cdp_config.crop_to_video and isinstance(target, dict) and target.get("w") and target.get("h"):
                rect = (
                    int(target["x"]),
                    int(target["y"]),
                    max(1, int(target["w"])),
                    max(1, int(target["h"])),
                )
                bw = int(target.get("boxW") or target["w"])
                bh = int(target.get("boxH") or target["h"])
                self._video_box_size = (max(1, bw), max(1, bh))
                sw = int(target.get("srcW") or 0)
                sh = int(target.get("srcH") or 0)
                self._video_src_size = (sw, sh) if (sw > 0 and sh > 0) else None
            else:
                rect = (0, 0, vw, vh)
                self._video_box_size = None
                self._video_src_size = None
            self._viewport_rect = rect
            self._last_probe_monotonic = time.monotonic()
            transitioned_3d_to_2d = (self._prev_pointer_locked is True and not pointer_locked)
            self._prev_pointer_locked = pointer_locked
            effective_recenter = bool(recenter or transitioned_3d_to_2d)
            self.actuator.update_surface(rect, pointer_locked=pointer_locked, recenter=effective_recenter)
            if transitioned_3d_to_2d and not recenter:
                try:
                    self.actuator.center_cursor()
                except Exception:
                    pass
        return self._viewport_rect

    def _update_cursor_sprite(self, cursor_css: str) -> None:
        with self._cursor_lock:
            if cursor_css == self._cursor_css_cached:
                return
        parsed = _parse_css_cursor_bgra(cursor_css)
        with self._cursor_lock:
            self._cursor_css_cached = cursor_css
            self._cursor_sprite_cached = parsed

    def _active_cursor_sprite(self) -> tuple[np.ndarray, int, int]:
        with self._cursor_lock:
            if self._cursor_sprite_cached is not None:
                return self._cursor_sprite_cached
            if self._default_cursor_sprite is None:
                self._default_cursor_sprite = _build_default_cursor_bgra()
            return self._default_cursor_sprite

    def _resize_browser_window(self, target_w: int, target_h: int) -> bool:
        """Resize the OS browser window so the inner <video> game canvas hits ``target_w x target_h``.

        Resizes the native browser window directly via ``Browser.setWindowBounds`` (never
        mutates page zoom or device metrics emulation). Accounts for browser toolbars,
        any surrounding webpage header/sidebar outside the <video> container, and
        ``window.devicePixelRatio`` so the rendered game canvas lands at exact physical
        ``target_w x target_h`` (e.g. 1280x720).
        """
        client = self._ensure_connected()
        params = {"targetId": self._attached_tab.target_id} if (self._attached_tab and self._attached_tab.target_id) else {}
        try:
            win = self._send(client, "Browser.getWindowForTarget", params)
        except Exception:
            if not params:
                return False
            try:
                win = self._send(client, "Browser.getWindowForTarget", {})
            except Exception as exc:
                print(f"[BrowserCDP] Warning: cannot query browser window for resize ({exc}).", flush=True)
                return False

        window_id = win.get("windowId")
        if window_id is None:
            return False
        bounds = win.get("bounds") if isinstance(win.get("bounds"), dict) else {}
        state = str(bounds.get("windowState") or "normal").lower()
        try:
            if state != "normal":
                self._send(
                    client,
                    "Browser.setWindowBounds",
                    {"windowId": window_id, "bounds": {"windowState": "normal"}},
                )
                self._sleep_settle()

            # Measure actual normal-window outer size, DPR, and inner <video> canvas size.
            self._probe_viewport(recenter=False)
            dpr = self._dpr if self._dpr > 0 else 1.0
            want_css_w = max(160, int(round(target_w / dpr)))
            want_css_h = max(90, int(round(target_h / dpr)))

            _, _, cur_canvas_w, cur_canvas_h = self._viewport_rect
            if abs(cur_canvas_w - want_css_w) <= 4 and abs(cur_canvas_h - want_css_h) <= 4:
                return True

            # Total non-video overhead = browser chrome (outer - inner) + page header/sidebar (inner - video_box).
            # Using video_box (pre-letterbox container) avoids adding transient black-bar space.
            ow, oh = self._outer_size
            box_w, box_h = self._video_box_size if self._video_box_size is not None else self._inner_size
            overhead_w = max(0, ow - box_w)
            overhead_h = max(0, oh - box_h)
            outer_w = want_css_w + overhead_w
            outer_h = want_css_h + overhead_h
            self._send(
                client,
                "Browser.setWindowBounds",
                {
                    "windowId": window_id,
                    "bounds": {"width": outer_w, "height": outer_h, "windowState": "normal"},
                },
            )
            self._sleep_settle()

            # Closed-loop calibration pass against the actual rendered <video> canvas size.
            self._probe_viewport(recenter=False)
            _, _, after_canvas_w, after_canvas_h = self._viewport_rect
            err_w = want_css_w - after_canvas_w
            err_h = want_css_h - after_canvas_h
            if (abs(err_w) > 4 or abs(err_h) > 4) and (abs(err_w) < 300 and abs(err_h) < 300):
                outer_w = max(200, outer_w + err_w)
                outer_h = max(150, outer_h + err_h)
                self._send(
                    client,
                    "Browser.setWindowBounds",
                    {
                        "windowId": window_id,
                        "bounds": {"width": outer_w, "height": outer_h, "windowState": "normal"},
                    },
                )
                self._sleep_settle()
                self._probe_viewport(recenter=False)

            _, _, final_w, final_h = self._viewport_rect
            phys_w, phys_h = int(round(final_w * dpr)), int(round(final_h * dpr))
            print(
                f"[BrowserCDP] Calibrated browser window -> inner canvas {phys_w}x{phys_h} "
                f"(target {target_w}x{target_h}, CSS {final_w}x{final_h} @ dpr={dpr:g}, outer {outer_w}x{outer_h})",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[BrowserCDP] Warning: failed to resize browser window ({exc}).", flush=True)
            return False

    def _apply_emulated_viewport(self, target_w: int, target_h: int) -> bool:
        """Lock tab viewport to physical ``target_w x target_h`` without changing OS window or DPR.

        Passing ``deviceScaleFactor=0`` preserves the display's native DPR so Chromium's
        compositor never rescales the GPU <video> layer and ``window.resize`` handlers
        never observe a stale DPR mismatch (which causes cloud-gaming SDKs like Welink to
        bounce between ``1600x900`` / ``1280x324`` / ``1280x720`` and flicker).

        Uses ceiling CSS sizing at fractional DPRs (e.g. 1.5x, 1.75x) so even-rounded cloud
        encoders land on exact ``target_w x target_h`` (e.g. 1280x720) instead of falling
        short (e.g. 1278x718), and waits briefly for both the ``<video>`` CSS box and cloud
        stream aspect ratio to finish renegotiating after startup or resume from pause.
        """
        client = self._ensure_connected()
        try:
            self._probe_viewport(recenter=False)
            dpr = self._dpr if self._dpr > 0 else 1.0
            css_w = max(160, int(math.ceil(int(target_w) / dpr - 1e-6)))
            css_h = max(90, int(math.ceil(int(target_h) / dpr - 1e-6)))
            metrics_params = {
                "width": css_w,
                "height": css_h,
                "deviceScaleFactor": 0,
                "mobile": False,
                "screenWidth": css_w,
                "screenHeight": css_h,
            }
            self._send(
                client,
                "Emulation.setDeviceMetricsOverride",
                metrics_params,
            )
            self._metrics_overridden = True
            self._emulated_metrics_params = metrics_params

            target_aspect = float(target_w) / max(1.0, float(target_h))
            settle_timeout = max(0.0, float(self._viewport_settle_timeout)) if self._settle_delay > 0 else 0.0
            deadline = time.monotonic() + settle_timeout
            max_checks = 24 if self._settle_delay > 0 else 2
            resize_sent = 0
            for attempt in range(max_checks):
                self._sleep_settle()
                _, _, cur_w, cur_h = self._probe_viewport(recenter=False)
                inner_ok = self._inner_size == (css_w, css_h)
                box_w, box_h = self._video_box_size if self._video_box_size is not None else (cur_w, cur_h)
                box_undersized = cur_w < css_w - 24 or cur_h < css_h - 24
                box_oversized = box_w > css_w + 16 or box_h > css_h + 16
                box_mismatch = inner_ok and (box_undersized or box_oversized)

                src_aspect_mismatch = False
                if self._video_src_size is not None:
                    sw, sh = self._video_src_size
                    if sw >= 200 and sh >= 150:
                        src_aspect = float(sw) / float(sh)
                        src_aspect_mismatch = abs(src_aspect - target_aspect) / target_aspect > 0.05

                if not box_mismatch and not src_aspect_mismatch:
                    break
                if (box_mismatch and resize_sent < 3) or (src_aspect_mismatch and attempt in (0, 3, 6) and resize_sent < 3):
                    try:
                        self._send(
                            client,
                            "Runtime.evaluate",
                            {"expression": "window.dispatchEvent(new Event('resize'))"},
                        )
                        resize_sent += 1
                    except Exception:
                        pass
                if self._settle_delay <= 0 or time.monotonic() >= deadline:
                    if resize_sent > 0 and attempt == 0:
                        continue
                    break

            phys_w, phys_h = int(round(css_w * dpr)), int(round(css_h * dpr))
            src_info = (
                f", video={self._video_src_size[0]}x{self._video_src_size[1]}"
                if self._video_src_size is not None
                else ""
            )
            print(
                f"[BrowserCDP] Locked tab viewport to {phys_w}x{phys_h} "
                f"(CSS {css_w}x{css_h} @ native dpr={dpr:g}{src_info}; OS window untouched, will restore on stop)",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[BrowserCDP] Warning: Emulation.setDeviceMetricsOverride failed ({exc}).", flush=True)
            return False

    def _install_mouse_shim(self) -> None:
        """Install capture-phase silent recenter + background virtual Pointer Lock shim."""
        client = self._ensure_connected()
        try:
            self._send(
                client,
                "Runtime.evaluate",
                {"expression": _JS_INSTALL_3D_MOUSE_SHIM, "returnByValue": True},
            )
        except Exception as exc:
            print(f"[BrowserCDP] Warning: failed to install 3D mouse shim ({exc}).", flush=True)
        try:
            res = self._send(
                client,
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": _JS_INSTALL_3D_MOUSE_SHIM},
            )
            ident = res.get("identifier") if isinstance(res, dict) else None
            if ident:
                self._new_doc_script_id = str(ident)
        except Exception:
            pass

    def _attach_page_hooks(self, client: CdpClient, *, resize_window: bool = True) -> None:
        """Install focus emulation, 3D mouse shim, and viewport lock on the attached tab."""
        try:
            self._send(client, "Page.enable")
        except Exception:
            pass
        if self.cdp_config.emulate_focus:
            try:
                self._send(
                    client,
                    "Emulation.setFocusEmulationEnabled",
                    {"enabled": True},
                )
            except Exception:
                pass
        self._install_mouse_shim()
        if self.cdp_config.viewport_mode == "emulate":
            tw, th = self._target_viewport_size()
            self._apply_emulated_viewport(tw, th)
        elif resize_window and self.cdp_config.viewport_mode == "window":
            tw, th = self._target_viewport_size()
            self._resize_browser_window(tw, th)

    def _detach_page_hooks(self, client: CdpClient, *, timeout: float = 0.5) -> None:
        """Completely restore the tab to its pre-hook state (shim, viewport, focus)."""
        metrics_overridden = self._metrics_overridden
        self._metrics_overridden = False
        script_id = self._new_doc_script_id
        self._new_doc_script_id = None
        self._prev_pointer_locked = None
        timed_out = False
        if client.connected:
            try:
                client.send(
                    "Runtime.evaluate",
                    {
                        "expression": (
                            "window.__lumine2MouseShim && "
                            "(window.__lumine2MouseShim.uninstall ? window.__lumine2MouseShim.uninstall() "
                            ": window.__lumine2MouseShim.disable())"
                        )
                    },
                    timeout=timeout,
                )
            except CdpTimeoutError:
                timed_out = True
            except Exception:
                pass
        if not timed_out and script_id and client.connected:
            try:
                client.send(
                    "Page.removeScriptToEvaluateOnNewDocument",
                    {"identifier": script_id},
                    timeout=timeout,
                )
            except CdpTimeoutError:
                timed_out = True
            except Exception:
                pass
        if not timed_out and metrics_overridden and client.connected:
            try:
                client.send("Emulation.clearDeviceMetricsOverride", {}, timeout=timeout)
                client.send(
                    "Runtime.evaluate",
                    {"expression": "window.dispatchEvent(new Event('resize'))"},
                    timeout=timeout,
                )
            except CdpTimeoutError:
                timed_out = True
            except Exception:
                pass
        if not timed_out and self.cdp_config.emulate_focus and client.connected:
            try:
                client.send("Emulation.setFocusEmulationEnabled", {"enabled": False}, timeout=timeout)
            except Exception:
                pass

    def attach_target(self) -> TargetInfo:
        client = self._ensure_connected()
        self._attach_page_hooks(client, resize_window=True)
        rect = self._probe_viewport(recenter=True)
        sx, sy = self.actuator.ui_mouse_scales()
        tab = self._attached_tab
        title = (tab.title if tab else "") or "Browser CDP Tab"
        url = tab.url if tab else self.cdp_config.cdp_url
        scale_mode = "explicit" if self.cdp_config.mouse_scale is not None else "auto 1920x1080"
        print(
            f"Attached to Browser CDP tab {title!r} ({url}) "
            f"surface={rect[2]}x{rect[3]} at ({rect[0]}, {rect[1]}) dpr={self._dpr:g} "
            f"ui_mouse_scale=({sx:.3f}, {sy:.3f}) [{scale_mode}]",
            flush=True,
        )
        return TargetInfo(
            target_id=tab.target_id if tab else "cdp:injected",
            pid=None,
            title=title,
            client_rect=rect,
            dpi_scale=self._dpr,
        )

    def prepare_reset_inputs(self, target: TargetInfo, env: Any) -> None:
        self._pause_event = getattr(env, "pause_event", None)
        self._probe_viewport(recenter=True)
        if not self.actuator.pointer_locked:
            try:
                self.actuator.center_cursor()
                self._sleep_settle()
                # Re-probe in case mouseenter caused the cloud game to enter 3D Pointer Lock.
                self._probe_viewport(recenter=False)
            except Exception:
                pass

    def on_pause(self, target: TargetInfo | None, env: Any) -> None:
        """Completely uninstall page hooks & viewport override on pause so manual play is 100% native."""
        self._capture_suspended.set()
        if self._stop_event is not None and self._stop_event.is_set():
            return
        client = self._client
        if client is None or not client.connected:
            return
        self._detach_page_hooks(client, timeout=0.5)

    def on_resume(self, target: TargetInfo | None, env: Any) -> None:
        """Re-install focus emulation, 3D mouse shim, and viewport lock when resuming from pause."""
        self._capture_suspended.set()
        try:
            client = self._ensure_connected()
            self._attach_page_hooks(client, resize_window=True)
            self._probe_viewport(recenter=True)
            if not self.actuator.pointer_locked:
                try:
                    self.actuator.center_cursor()
                    self._sleep_settle()
                    self._probe_viewport(recenter=False)
                except Exception:
                    pass
        finally:
            self._capture_suspended.clear()

    def is_ui_cursor_active(self, target: TargetInfo | None, mapper: Any) -> bool:
        return not self.actuator.pointer_locked

    def ui_cursor_sync_settings(self) -> tuple[float, float, bool]:
        """Give cloud gaming generous RTT settle buffers on 2D UI moves and clicks/scrolls."""
        return (
            self.cdp_config.ui_move_sync_timeout,
            self.cdp_config.ui_click_sync_timeout,
            True,
        )

    def ui_cursor_sync_min_waits(self) -> tuple[float, float]:
        """Minimum RTT wait before accepting post-move / post-click cloud frames."""
        return (
            self.cdp_config.ui_move_min_wait,
            self.cdp_config.ui_click_min_wait,
        )

    def ui_click_hover_slices(self) -> int:
        return self.cdp_config.ui_click_hover_slices

    def ui_click_pre_delay_seconds(self) -> float:
        return self.cdp_config.ui_click_pre_delay

    def postprocess_observation_frame(
        self, frame: np.ndarray, target: TargetInfo | None
    ) -> np.ndarray:
        """Overlay the 2D UI cursor onto cloud frames (cloud video strips the OS cursor)."""
        if not self.cdp_config.draw_virtual_cursor or frame is None:
            return frame
        if frame.ndim != 3 or frame.shape[2] != 3:
            return frame
        (sx, sy, sw, sh), (cx, cy), pointer_locked = self.actuator.cursor_state()
        if pointer_locked:
            return frame
        fh, fw = frame.shape[:2]
        if fh <= 0 or fw <= 0 or sw <= 0 or sh <= 0:
            return frame
        nx = max(0.0, min(1.0, (cx - sx) / float(sw)))
        ny = max(0.0, min(1.0, (cy - sy) / float(sh)))
        px = int(round(nx * (fw - 1)))
        py = int(round(ny * (fh - 1)))
        sprite, hot_x, hot_y = self._active_cursor_sprite()
        # Scale cursor proportionally to match captured frame resolution vs CSS video height.
        scale = max(0.5, min(1.5, float(fh) / max(1.0, float(sh))))
        return _overlay_cursor_bgra(frame, sprite, px, py, hot_x, hot_y, scale=scale)

    def is_target_alive(self, target: TargetInfo | None) -> bool:
        return self._client is None or self._client.connected

    def uses_deferred_target_capture(self) -> bool:
        return True

    def should_discard_pre_reset_frame(self) -> bool:
        # Discard frames captured before prepare_reset_inputs() centers the cloud cursor.
        return True

    def _crop_frame_to_surface(self, frame: np.ndarray | None) -> np.ndarray | None:
        """Crop a full-viewport screenshot to the detected <video> rect in Python (zero CDP flicker)."""
        if frame is None or not self.cdp_config.crop_to_video:
            return frame
        fh, fw = frame.shape[:2]
        inner_w, inner_h = self._inner_size
        vx, vy, vw, vh = self._viewport_rect
        if inner_w <= 0 or inner_h <= 0 or vw <= 0 or vh <= 0:
            return frame
        if vx <= 0 and vy <= 0 and vw >= inner_w and vh >= inner_h:
            return frame
        rx = fw / float(inner_w)
        ry = fh / float(inner_h)
        x0 = max(0, min(fw - 1, int(round(vx * rx))))
        y0 = max(0, min(fh - 1, int(round(vy * ry))))
        x1 = max(x0 + 1, min(fw, int(round((vx + vw) * rx))))
        y1 = max(y0 + 1, min(fh, int(round((vy + vh) * ry))))
        if x0 == 0 and y0 == 0 and x1 == fw and y1 == fh:
            return frame
        return frame[y0:y1, x0:x1].copy()

    def _snap_near_target_frame(self, frame: np.ndarray | None) -> np.ndarray | None:
        """Snap ±8px fractional-DPR / even-encoder rounding (e.g. 1278x718 or 1281x721) to exact target."""
        if frame is None or frame.ndim != 3:
            return frame
        tw, th = self._target_viewport_size()
        fh, fw = frame.shape[:2]
        if (fw != tw or fh != th) and abs(fw - tw) <= 8 and abs(fh - th) <= 8:
            interp = cv2.INTER_AREA if (fw > tw or fh > th) else cv2.INTER_LINEAR
            return cv2.resize(frame, (tw, th), interpolation=interp)
        return frame

    def _capture_screenshot_bgr(self) -> np.ndarray | None:
        client = self._ensure_connected()
        now = time.monotonic()
        if (now - self._last_probe_monotonic) >= 0.25:
            self._probe_viewport(recenter=False)
        # Never pass `clip` or fractional `scale` to Page.captureScreenshot in headed Chrome:
        # Chromium mutates device metrics / compositor scale on each clipped screenshot and
        # causes visible canvas flickering. Capture full surface and crop locally in numpy (<0.1ms).
        params: dict[str, Any] = {
            "format": "jpeg",
            "quality": self.cdp_config.jpeg_quality,
            "fromSurface": True,
        }
        res = self._send(client, "Page.captureScreenshot", params)
        frame = decode_jpeg_base64_to_bgr(str(res.get("data") or ""))
        return self._snap_near_target_frame(self._crop_frame_to_surface(frame))

    def _capture_video_bgr(self) -> np.ndarray | None:
        client = self._ensure_connected()
        now = time.monotonic()
        if (now - self._last_probe_monotonic) >= 0.25:
            self._probe_viewport(recenter=False)
        q = max(0.1, min(1.0, self.cdp_config.jpeg_quality / 100.0))
        tw, th = self._target_viewport_size()
        expr = f"({_JS_GRAB_VIDEO_JPEG})({q:.2f}, {int(tw)}, {int(th)})"
        res = self._send(
            client,
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True},
        )
        val = (res.get("result") or {}).get("value")
        if isinstance(val, dict) and val.get("ok") and val.get("data"):
            frame = decode_jpeg_base64_to_bgr(str(val["data"]))
            # Guard against WebGL canvases with preserveDrawingBuffer=false returning pure black.
            if frame is not None and not (val.get("tag") == "CANVAS" and int(frame.max()) == 0):
                return self._snap_near_target_frame(frame)
        if not self._video_grab_fallback_logged:
            reason = val.get("reason") if isinstance(val, dict) else "unavailable"
            print(
                f"[BrowserCDP] cdp_video grab unavailable ({reason}); falling back to cdp_screenshot.",
                flush=True,
            )
            self._video_grab_fallback_logged = True
        return self._capture_screenshot_bgr()

    def start_initial_capture(
        self,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        pause_event: threading.Event | None = None,
    ) -> CaptureHandle | None:
        # Deferred until attach_target() binds the browser CDP tab.
        return None

    def start_target_capture(
        self,
        target: TargetInfo,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
    ) -> CaptureHandle | None:
        grab_fn = (
            self._capture_video_bgr
            if self.config.capture_method == "cdp_video"
            else self._capture_screenshot_bgr
        )
        return _CdpCaptureHandle(
            grab_fn,
            on_frame,
            on_error,
            on_closed,
            fps=self.cdp_config.capture_fps,
            pause_event=self._pause_event,
            suspend_event=self._capture_suspended,
            stop_event=self._stop_event,
            recover_fn=self._recover_from_timeout,
        )

    def describe_startup(self) -> tuple[str, str]:
        target = self.cdp_config.cdp_url
        if self.cdp_config.target_id:
            target = f"{target} (tab={self.cdp_config.target_id[:12]})"
        elif self.cdp_config.url_contains:
            target = f"{target} (url~={self.cdp_config.url_contains!r})"
        elif self.cdp_config.title_contains:
            target = f"{target} (title~={self.cdp_config.title_contains!r})"
        input_desc = f"browser:cdp (background trusted DOM input via {target})"
        capture_desc = f"browser:{self.config.capture_method} ({target} @ {self.cdp_config.capture_fps:g} FPS)"
        return input_desc, capture_desc

    def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            # Fast bounded cleanup: restore shim, viewport, and focus emulation, then close WS.
            self._detach_page_hooks(client, timeout=0.4)
            client.close()
