"""Lossless JSON-compatible binary masks in row-major run-length encoding."""

import numpy as np


def encode_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError('Mask must be two-dimensional')
    flat = (mask > 0).astype(np.uint8).ravel()
    changes = np.flatnonzero(np.diff(np.r_[0,flat,0]))
    lengths = np.diff(np.r_[0,changes,len(flat)]).astype(int)
    # Alternating zero/one lengths, starting with zero (possibly empty).
    return {'size':list(mask.shape), 'counts':lengths.tolist(), 'order':'C'}


def decode_mask(encoded):
    shape = encoded['size']
    counts = np.asarray(encoded['counts'])
    if (len(shape)!=2 or any(not isinstance(v,int) or v<0 for v in shape)
            or encoded.get('order')!='C' or counts.ndim!=1
            or not np.issubdtype(counts.dtype,np.integer) or (counts<0).any()
            or sum(map(int,counts))!=shape[0]*shape[1]):
        raise ValueError('Invalid mask encoding')
    return np.repeat(np.arange(len(counts))%2,counts).reshape(shape).astype(np.uint8)
