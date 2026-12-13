"""Matched fine and parent interventions for RC-DEV-DETAIL. No reference inputs."""
import numpy as np

FINE = (16, 24)
PARENT = (4, 6)
POSITIONS = FINE[0] * FINE[1]


def rectangles(bounds, shape):
    """Integer half-open y0,x0,y1,x1 windows of positive pixel overlap."""
    y, x, h, w = map(int, bounds)
    rows, cols = shape
    i, j = np.indices(shape).reshape(2, -1)
    return np.column_stack((y + i*h//rows, x + j*w//cols,
                            y + ((i+1)*h+rows-1)//rows, x + ((j+1)*w+cols-1)//cols))


def parent_indices():
    rows, cols = np.indices(FINE).reshape(2, -1)
    return (rows//4)*PARENT[1] + cols//4


def changes(image, bounds):
    """One sparse replacement per fine address per scale in row-major order.

    The target is the least L1 capacity among a fine window, its opposite, its
    parent and that parent's opposite. Zero is retained for an entire quartet.
    Floating point checks compare actual changes in the float32 network input.
    """
    fine = rectangles(bounds, FINE)
    coarse = rectangles(bounds, PARENT)
    windows = np.vstack([fine, coarse])
    pixels = np.arange(image.size, dtype=np.int32).reshape(image.shape)
    parts = []
    for y0, x0, y1, x1 in windows:
        v = image[y0:y1, x0:x1].astype(np.float64).ravel()
        ids = pixels[y0:y1, x0:x1].ravel()
        delta = np.median(v)-v
        parts.append((ids, v, delta, np.abs(delta).sum()))
    at = np.r_[np.arange(POSITIONS), POSITIONS+parent_indices()]
    limits = np.array([part[3] for part in parts])[at].reshape(2, POSITIONS)
    common = limits.min(axis=0)
    target = np.minimum(common, common[::-1])
    index, values, doses, sizes = [], [], [], []
    for k, slot in enumerate(at):
        ids, v, delta, limit = parts[slot]
        amount = target[k % POSITIONS]
        result = (v + delta*(amount/limit)).astype(np.float32) if amount else v.astype(np.float32)
        index.append(ids + k*image.size)
        values.append(result)
        sizes.append(len(v))
        doses.append(np.abs(result-v).sum())
    return dict(index=np.concatenate(index), values=np.concatenate(values),
                sizes=np.array(sizes).reshape(2, POSITIONS),
                dose=np.array(doses).reshape(2, POSITIONS), target=target)


def render(image, index, values):
    """Restore the full set of 384 fine and 384 matched-parent inputs."""
    bank = np.broadcast_to(image, (2*POSITIONS, *image.shape)).copy()
    bank.ravel()[index] = values
    return bank


def fractions(boxes, shape=FINE):
    """Area proportions on the continuous unpadded valid field."""
    x0, y0, x1, y1 = np.asarray(boxes, dtype=np.float64).T
    rows, cols = shape

    def span(lo, hi, n):
        edges = np.linspace(0., 1., n+1)
        overlap = np.diff(np.clip(edges, lo[:, None], hi[:, None]), axis=1)
        return overlap / (hi-lo)[:, None]

    return (span(y0, y1, rows)[:, :, None] * span(x0, x1, cols)[:, None, :]).reshape(len(x0), -1)


def contrasts(response, boxes):
    """Query × stream × address to own and leave-one-query-out contrasts."""
    opposite = 1.-boxes[:, [2, 3, 0, 1]]
    delta = fractions(boxes) - fractions(opposite)
    own = np.einsum("ij,isj->is", delta, response)
    prior = (delta @ response.sum(axis=0).T - own) / (len(boxes)-1)
    return own, prior
