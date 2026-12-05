"""Gradient bias, operand tail, product error, and weight health diagnostics for NVFP4 pretraining."""
from __future__ import annotations

import math
import time

E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)
GROUP, WINDOW = 16, 128
SQRT3 = math.sqrt(3.)
RECIPES = ("nv25", "morse_4d", "mosaic_sr")
NEAR = .05


def e2m1(y, *, stochastic=False, generator=None):
    """E2M1 values of y (already divided by its decode scale), saturating at 6: nearest-even or stochastic."""
    import torch
    from .quartet2_backward import _codes_rne, _values
    if not stochastic:
        return _values(_codes_rne(y))
    grid = y.new_tensor(E2M1)
    magnitude = y.abs().clamp_max(6.)
    upper = torch.bucketize(magnitude, grid).clamp(1, 7)
    high, low = grid[upper], grid[upper - 1]
    draw = torch.rand(magnitude.shape, generator=generator, device=y.device)
    return torch.where(draw * (high - low) < magnitude - low, high, low) * torch.where(torch.signbit(y), -1., 1.)


def pad(matrix, multiple=WINDOW):
    import torch
    extra = -matrix.shape[1] % multiple
    return torch.nn.functional.pad(matrix, (0, extra)) if extra else matrix


def rotate(matrix, transform):
    size = transform.shape[0]
    rows, cols = matrix.shape
    return (matrix.reshape(rows, cols // size, size) @ transform).reshape(rows, cols)


def hadamard(size, signs=None):
    import torch
    h = torch.ones((1, 1))
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    h = h / math.sqrt(size)
    return h if signs is None else signs.float().cpu()[:, None] * h


def random_signs(size, generator=None, device="cpu"):
    import torch
    return torch.randint(0, 2, (size,), generator=generator, device=device).float() * 2 - 1


def nvfp4(x, *, two_d=False, stochastic=False, generator=None, amax=None):
    """Emulate TE NVFP4 decode of a 2D FP32 matrix along its last dimension (16x16 tiles when two_d)."""
    import torch
    rows, cols = x.shape
    amax = x.abs().amax() if amax is None else x.new_tensor(float(amax))
    encode = 448. * 6. / amax if float(amax) > 0 else x.new_tensor(1.)
    if two_d:
        tiles = x.reshape(rows // GROUP, GROUP, cols // GROUP, GROUP).abs().amax((1, 3))
        group_amax = tiles.repeat_interleave(GROUP, 0)
    else:
        group_amax = x.reshape(rows, cols // GROUP, GROUP).abs().amax(-1)
    scale = (group_amax / 6. * encode).clamp_max(448.).to(torch.float8_e4m3fn).float()
    decode = (scale / encode).repeat_interleave(GROUP, 1)
    y = torch.where(decode > 0, x / torch.where(decode > 0, decode, 1.), 0.)
    return e2m1(y, stochastic=stochastic, generator=generator) * decode, scale


def morse_rule(x, dither, rule, constant):
    """Emulate Morse decode of FP32 rows with power-of-two tensor shift and E4M3 group scales."""
    import torch
    from . import morse
    from .quartet2_backward import _values
    base = 2.0 ** dither
    codes, scale = morse.quantize(x, base, 2.0 ** -dither, rule)
    k = morse.shift(scale.max()).float()
    stored = (scale * torch.exp2(-k)).to(torch.float8_e4m3fn).float() * torch.exp2(k)
    return _values(codes) * (stored * base).repeat_interleave(GROUP, 1) / constant, stored


def te_agreement(x, *, two_d=False):
    import torch
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
    from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef, cast_from_fp4x2
    value = x.bfloat16().contiguous()
    te = NVFP4Quantizer(rowwise=True, columnwise=False, with_2d_quantization=two_d)(value).dequantize(dtype=torch.float32)
    ours, _ = nvfp4(value.float(), two_d=two_d)
    amax = value.float().abs().amax()
    codes, scales = NVFP4QuantizerRef._quantize_blockwise_reference(value.float(), amax, 16, 16 if two_d else 1,
                                                                    pow_2_scales=False, eps=0.)
    reference = (cast_from_fp4x2(codes, torch.float32) * scales.float().repeat_interleave(GROUP, 1)
                 * (amax / (448. * 6.)))
    close = lambda a, b: float(((a - b).abs() <= 1e-6 * b.abs().amax()).double().mean())
    return {"kernel_close": close(ours, te), "kernel_max_abs_diff": float((te - ours).abs().max()),
            "reference_close": close(ours, reference), "reference_max_abs_diff": float((reference - ours).abs().max()),
            "kernel_vs_reference_close": close(te, reference), "max_abs": float(te.abs().max())}


def operand_metrics(source, decoded, scales):
    import torch
    nonzero = source != 0
    flushed = nonzero & (decoded == 0)
    energy = source.double().square().sum()
    groups = source.reshape(source.shape[0], -1, GROUP).abs().amax(-1) > 0
    scales = scales.reshape(groups.shape) if scales.numel() == groups.numel() else None
    peak = decoded.abs().amax(-1, keepdim=True)
    return {"ftz": float(flushed.sum() / nonzero.sum().clamp_min(1)),
            "ftz_energy": float(source.double()[flushed].square().sum() / energy.clamp_min(1e-300)),
            "rel_mse": float((decoded.double() - source.double()).square().sum() / energy.clamp_min(1e-300)),
            "zero_group_scale": (float(((scales == 0) & groups).sum() / groups.sum().clamp_min(1))
                                 if scales is not None else None),
            "row_peak_zero": float((peak == 0).float().mean())}


def tensor_stats(x, *, channels_dim=None):
    import torch
    v = x.double()
    second = v.square().mean()
    rms = second.sqrt()
    result = {"rms": float(rms), "absmax": float(v.abs().max()),
              "crest": float(v.abs().max() / rms.clamp_min(1e-300)),
              "kurtosis": float(v.pow(4).mean() / second.square().clamp_min(1e-300)),
              "outlier_6rms": float((v.abs() > 6 * rms).double().mean()),
              "outlier_20rms": float((v.abs() > 20 * rms).double().mean()),
              "exact_zero": float((v == 0).double().mean()),
              "tiny_1e12": float((v.abs() < 1e-12).double().mean())}
    if channels_dim is not None:
        norms = v.square().sum(1 - channels_dim).sqrt()
        median = norms.median().clamp_min(1e-300)
        q = torch.quantile(norms.float(), norms.new_tensor((0., .01, .5, .99, 1.)).float())
        result.update({"channel_norm_q0": float(q[0] / median), "channel_norm_q01": float(q[1] / median),
                       "channel_norm_q99": float(q[3] / median), "channel_norm_q100": float(q[4] / median),
                       "channel_collapsed_1e3": float((norms < 1e-3 * median).double().mean())})
    return result


def near_boundary(x, decode):
    import torch
    nonzero = x != 0
    y = (x / torch.where(decode > 0, decode, 1.)).abs()
    mids = y.new_tensor((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.))
    spacing = y.new_tensor((.5, .5, .5, .5, 1., 1., 2.))
    index = torch.bucketize(y.clamp_max(6.), mids).clamp(1, 6)
    near = torch.minimum((y - mids[index - 1]).abs() / spacing[index - 1], (y - mids[index]).abs() / spacing[index])
    return float(((near < NEAR) & nonzero & (y < 6.)).sum() / nonzero.sum().clamp_min(1))


class _Products:
    def __init__(self, reference):
        import torch
        self.reference = reference
        self.norm2 = float(reference.double().square().sum())
        self.mean = torch.zeros_like(reference)
        self.sum_err2, self.cos, self.zero, self.count = 0., 0., 0., 0

    def add(self, product):
        import torch
        self.count += 1
        self.mean += (product - self.mean) / self.count
        self.sum_err2 += float((product.double() - self.reference.double()).square().sum())
        self.cos += float(torch.nn.functional.cosine_similarity(product.flatten().double(),
                                                                 self.reference.flatten().double(), 0))
        self.zero += float((product == 0).double().mean())

    def metrics(self):
        k, norm2 = self.count, max(self.norm2, 1e-300)
        mse = self.sum_err2 / k
        bias2 = float((self.mean.double() - self.reference.double()).square().sum())
        variance = max(mse - bias2, 0.) * k / max(k - 1, 1)
        return {"rel_mse": mse / norm2, "rel_err": math.sqrt(mse / norm2), "cos": self.cos / k,
                "bias2": (bias2 - variance / k) / norm2, "variance": variance / norm2,
                "zero_frac": self.zero / k, "reference_zero_frac": float((self.reference == 0).double().mean()),
                "draws": k}


def _encoders(recipe, generator, constant):
    import torch
    from . import morse

    def fwd(x, weight):
        if recipe == "nv25":
            return nvfp4(x, two_d=weight)
        rule = "4d" if recipe == "morse_4d" else "2d"
        return morse_rule(x, 0., rule, 1.)

    def rotation(device):
        if recipe == "nv25":
            return None
        if recipe == "morse_4d":
            return morse.rotations(1, device, generator, block=64)[0]
        return hadamard(WINDOW, random_signs(WINDOW, generator, device)).to(device)

    def dither():
        return float(torch.rand((), generator=generator, device=generator.device))

    def gradient(value, transform, wgrad):
        if recipe == "nv25":
            return nvfp4(rotate(value, transform) if wgrad else value, stochastic=True, generator=generator)
        if recipe == "morse_4d":
            return morse_rule(rotate(value, transform), dither(), "4d", constant)
        return nvfp4(rotate(value, transform), stochastic=True, generator=generator)

    def saved(value, transform, wgrad):
        if recipe == "nv25":
            return nvfp4(rotate(value, transform) if wgrad else value)
        if recipe == "morse_4d":
            return morse_rule(rotate(value, transform), dither(), "4d", constant)
        return morse_rule(rotate(value, transform), 0., "2d", 1.)

    return fwd, rotation, gradient, saved


def linear_battery(x, weight, dy, *, draws=4, generator=None, recipes=RECIPES):
    import torch
    from . import morse
    x, weight, dy = (t.reshape(-1, t.shape[-1]).float() for t in (x, weight, dy))
    tokens, inputs, outputs = x.shape[0], x.shape[1], weight.shape[0]
    if dy.shape != (tokens, outputs) or weight.shape[1] != inputs:
        raise ValueError("linear operands disagree")
    references = {"fprop": x @ weight.T, "dgrad": dy @ weight, "wgrad": dy.T @ x}
    sixteen = hadamard(GROUP, random_signs(GROUP, torch.Generator().manual_seed(16))).to(x.device)
    result = {"operands": {"x": tensor_stats(x, channels_dim=1), "w": tensor_stats(weight, channels_dim=0),
                           "w_in": tensor_stats(weight, channels_dim=1), "dy": tensor_stats(dy, channels_dim=1)}}
    for recipe in recipes:
        fwd, rotation, gradient, saved = _encoders(recipe, generator, morse.CONSTANTS["4d"])
        xq, xs = fwd(pad(x, GROUP), False)
        wq, ws = fwd(pad(weight, GROUP), recipe == "nv25")
        xq, wq = xq[:, :inputs], wq[:, :inputs]
        row = {"x": operand_metrics(pad(x, GROUP), pad(xq, GROUP), xs),
               "w": operand_metrics(pad(weight, GROUP), pad(wq, GROUP), ws)}
        products = {"fprop": _Products(references["fprop"])}
        products["fprop"].add(xq @ wq.T)
        stats = {"dgrad_a": [], "dgrad_b": [], "wgrad_a": [], "wgrad_b": []}
        products["dgrad"], products["wgrad"] = _Products(references["dgrad"]), _Products(references["wgrad"])
        for _ in range(draws):
            h = rotation(x.device)
            a_src = pad(dy)
            a, a_scale = gradient(a_src, h, False)
            if recipe == "nv25":
                b_src = pad(wq.T.contiguous())
                b, b_scale = b_src, None
            else:
                b_src = rotate(pad(wq.T.contiguous()), h)
                b, b_scale = saved(pad(wq.T.contiguous()), h, False)
            products["dgrad"].add(a @ b.T)
            stats["dgrad_a"].append(operand_metrics(a_src if recipe == "nv25" else rotate(a_src, h), a, a_scale))
            if b_scale is not None:
                stats["dgrad_b"].append(operand_metrics(b_src, b, b_scale))
            t = sixteen if recipe == "nv25" else h
            a_src = dy.T.contiguous()
            a, a_scale = gradient(a_src, t, True)
            b_src = (x if recipe == "nv25" else xq).T.contiguous()
            b, b_scale = saved(b_src, t, True)
            products["wgrad"].add(a @ b.T)
            stats["wgrad_a"].append(operand_metrics(rotate(a_src, t), a, a_scale))
            stats["wgrad_b"].append(operand_metrics(rotate(b_src, t), b, b_scale))
        for key, rows in stats.items():
            if rows:
                row[key] = {name: (None if rows[0][name] is None else sum(r[name] for r in rows) / len(rows))
                            for name in rows[0]}
        row.update({phase: value.metrics() for phase, value in products.items()})
        decode = nvfp4_decode_scales(weight) if recipe == "nv25" else None
        if decode is not None:
            row["w_near_boundary"] = near_boundary(weight, decode)
        result[recipe] = row
    return result


def nvfp4_decode_scales(weight):
    import torch
    rows, cols = weight.shape
    padded = pad(pad(weight.float(), GROUP).T.contiguous(), GROUP).T.contiguous()
    amax = padded.abs().amax()
    encode = 448. * 6. / amax if float(amax) > 0 else padded.new_tensor(1.)
    tiles = padded.reshape(padded.shape[0] // GROUP, GROUP, padded.shape[1] // GROUP, GROUP).abs().amax((1, 3))
    scale = (tiles / 6. * encode).clamp_max(448.).to(torch.float8_e4m3fn).float() / encode
    return scale.repeat_interleave(GROUP, 0).repeat_interleave(GROUP, 1)[:rows, :cols]


def weight_codes(weight, recipe):
    import torch
    from .quartet2_backward import _codes_rne
    if recipe == "nv25":
        decode = nvfp4_decode_scales(weight)
        values = torch.where(decode > 0, weight.float() / torch.where(decode > 0, decode, 1.), 0.)
    else:
        decoded, stored = morse_rule(pad(weight.float(), GROUP), 0., "4d" if recipe == "morse_4d" else "2d", 1.)
        scale = stored.repeat_interleave(GROUP, 1)
        values = torch.where(scale > 0, decoded / torch.where(scale > 0, scale, 1.), 0.)[:, :weight.shape[1]]
    return _codes_rne(values)


def polar(matrix, steps=5):
    x = matrix.float()
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = 3.4445 * x + (-4.7750 * s + 2.0315 * s @ s) @ x
    return x.mT if tall else x


def _update_cos(blocks, reference):
    dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(blocks, reference))
    norm = math.sqrt(sum(float(a.double().square().sum()) for a in blocks)
                     * sum(float(b.double().square().sum()) for b in reference))
    return dot / max(norm, 1e-300)


class GradientMoments:
    """Streaming per-parameter gradient bias, variance, SNR, and Muon update-direction cosine over K draws."""

    def __init__(self, reference, blocks=None):
        import torch
        self.reference = {name: value.detach().float().clone() for name, value in reference.items()}
        self.sum = {name: torch.zeros_like(value) for name, value in self.reference.items()}
        self.sum2 = {name: torch.zeros_like(value) for name, value in self.reference.items()}
        self.err2 = {name: 0. for name in self.reference}
        self.cos = {name: 0. for name in self.reference}
        self.zero = {name: 0. for name in self.reference}
        self.count = 0
        self.blocks = blocks
        self.reference_update, self.update = {}, {}
        if blocks is not None:
            for name, ref in self.reference.items():
                parts = blocks(name, ref)
                if parts is not None:
                    self.reference_update[name] = [polar(part) for part in parts]
                    self.update[name] = 0.

    def add(self, gradient):
        import torch
        self.count += 1
        for name, ref in self.reference.items():
            g = gradient[name].float()
            self.sum[name] += g
            self.sum2[name] += g.square()
            self.err2[name] += float((g.double() - ref.double()).square().sum())
            self.cos[name] += float(torch.nn.functional.cosine_similarity(g.flatten().double(), ref.flatten().double(), 0))
            self.zero[name] += float((g == 0).double().mean())
            if name in self.update:
                self.update[name] += _update_cos([polar(part) for part in self.blocks(name, g)],
                                                 self.reference_update[name])

    def metrics(self, name):
        k, ref = self.count, self.reference[name].double()
        norm2 = max(float(ref.square().sum()), 1e-300)
        mean = self.sum[name].double() / k
        per_variance = ((self.sum2[name].double() - k * mean.square()) / max(k - 1, 1)).clamp_min(0)
        variance = float(per_variance.sum())
        bias2 = float((mean - ref).square().sum())
        noise = per_variance.sqrt()
        coordinates = ref.numel()
        row = {"reference_norm": math.sqrt(norm2), "rel_err": math.sqrt(self.err2[name] / k / norm2),
               "cos": self.cos[name] / k, "bias2": (bias2 - variance / k) / norm2, "variance": variance / norm2,
               "snr_rms": math.sqrt(norm2 / coordinates) / max(math.sqrt(variance / coordinates), 1e-300),
               "below_sqrt3_noise": float((ref.abs() < SQRT3 * noise).double().mean()),
               "zero_frac": self.zero[name] / k, "reference_zero_frac": float((ref == 0).double().mean()),
               "draws": k}
        if name in self.update:
            row["update_cos"] = self.update[name] / k
            row["update_cos_mean"] = _update_cos([polar(part) for part in self.blocks(name, mean.float())],
                                                 self.reference_update[name])
        return row


def aggregate(rows, key):
    groups = {}
    for name, row in rows.items():
        groups.setdefault(key(name), []).append(row)
    result = {}
    for group, members in groups.items():
        fields = {field for member in members for field, value in member.items() if isinstance(value, (int, float))}
        result[group] = {field: sum(m[field] for m in members if isinstance(m.get(field), (int, float)))
                         / sum(isinstance(m.get(field), (int, float)) for m in members) for field in sorted(fields)}
    return result


def module_kind(name):
    parts = name.removesuffix(".weight").split(".")
    return ".".join(parts[3:]) if parts[:2] == ["decoder", "layers"] else ".".join(parts)


def layer_index(name):
    parts = name.split(".")
    return int(parts[2]) if parts[:2] == ["decoder", "layers"] else -1


class WeightMonitor:
    def __init__(self, modules, interval, directory, rank, world):
        names = sorted(modules)
        self.modules = {name: modules[name] for index, name in enumerate(names) if index % world == rank}
        self.interval, self.directory, self.rank = interval, directory, rank
        self.base = self.middle = self.row = None

    def _codes(self):
        return {name: {recipe: weight_codes(module.weight.detach(), recipe) for recipe in RECIPES}
                for name, module in self.modules.items()}

    def after_update(self, step):
        import torch
        from .evidence import atomic_json
        phase = step % self.interval
        if phase not in (0, 1, 2):
            return
        with torch.no_grad():
            if phase == 0:
                self.base, self.middle = self._codes(), None
                self.row = {}
                for name, module in self.modules.items():
                    w = module.weight.detach().float()
                    self.row[name] = {**{f"out_{k}": v for k, v in tensor_stats(w, channels_dim=0).items()},
                                      **{f"in_{k}": v for k, v in tensor_stats(w, channels_dim=1).items()
                                         if k.startswith("channel")},
                                      "nv25_near_boundary": near_boundary(w, nvfp4_decode_scales(w))}
                return
            if self.base is None or (phase == 2 and self.middle is None):
                return
            codes = self._codes()
            for name, by_recipe in codes.items():
                for recipe, current in by_recipe.items():
                    previous = self.base[name][recipe] if phase == 1 else self.middle[name][recipe]
                    self.row[name][f"{recipe}_flip_{phase - 1}{phase}"] = float((current != previous).float().mean())
                    if phase == 2:
                        returned = (current == self.base[name][recipe]) & (self.middle[name][recipe] != self.base[name][recipe])
                        self.row[name][f"{recipe}_flip_return"] = float(returned.float().mean())
            if phase == 1:
                self.middle = codes
                return
            atomic_json(self.directory / f"weights-{step - 2:07d}-rank-{self.rank:04d}.json",
                        {"schema": 1, "step": step - 2, "rank": self.rank, "modules": self.row})
            self.base = self.middle = self.row = None


def gemm_input(module, x):
    import torch
    weight = getattr(module, "layer_norm_weight", None)
    if weight is None:
        return x
    v = x.float()
    gamma = weight.float() + 1 if getattr(module, "zero_centered_gamma", False) else weight.float()
    if module.normalization == "RMSNorm":
        return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + module.eps) * gamma
    bias = getattr(module, "layer_norm_bias", None)
    return torch.nn.functional.layer_norm(v, v.shape[-1:], gamma, None if bias is None else bias.float(), module.eps)


def operand_tails(x, stride=7):
    rows = x.reshape(-1, x.shape[-1])[::stride].float()
    amax = max(float(x.max()), -float(x.min()))
    source = pad(rows, GROUP)
    decoded, scales = nvfp4(source, amax=amax)
    return {**tensor_stats(rows, channels_dim=1), "tensor_absmax": amax, "rows": rows.shape[0],
            **{f"nvfp4_{key}": value for key, value in operand_metrics(source, decoded, scales).items()}}


def _finite(value):
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    return value if not isinstance(value, float) or math.isfinite(value) else None


class OperandMonitor:
    def __init__(self, modules, interval, directory, rank):
        self.interval, self.directory, self.rank = interval, directory, rank
        self.rows, self.armed, self.seconds = {}, False, 0.
        self.handles = [module.register_forward_hook(self._forward(name), with_kwargs=True)
                        for name, module in modules.items()]

    def _measure(self, name, operand, compute):
        import torch
        started = time.perf_counter()
        try:
            with torch.no_grad():
                self.rows[name][operand] = compute()
        except Exception as error:
            self.rows[name][operand] = {"error": repr(error)[:300]}
        self.seconds += time.perf_counter() - started

    def _forward(self, name):
        def hook(module, args, kwargs, output):
            import torch
            if not self.armed or name in self.rows or not torch.is_grad_enabled():
                return
            x = args[0] if args else next(iter(kwargs.values()))
            self.rows[name] = {}
            self._measure(name, "x", lambda: operand_tails(gemm_input(module, x.detach())))
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor.requires_grad:
                tensor.register_hook(lambda gradient: self._measure(name, "dy", lambda: operand_tails(gradient.detach())))
        return hook

    def before_update(self, step):
        self.armed, self.rows, self.seconds = step % self.interval == 0, {}, 0.

    def after_update(self, step):
        from .evidence import atomic_json
        if not self.armed:
            return
        self.armed = False
        atomic_json(self.directory / f"operands-{step:07d}-rank-{self.rank:04d}.json",
                    _finite({"schema": 1, "step": step, "rank": self.rank, "seconds": self.seconds,
                             "modules": self.rows}))
        self.rows = {}
