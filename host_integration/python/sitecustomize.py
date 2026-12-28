import os
import sys

def _ds41_apply_dspark_tiny_decode_patches() -> None:
    if os.environ.get("DS41_ASM_DSPARK_TINY_DECODE", "1") == "0":
        return
    try:
        dcap = int(os.environ.get("DS41_ASM_DSPARK_TINY_DECODE_MAX_M", "7"))
    except ValueError:
        dcap = 7
    try:
        mcap = int(os.environ.get("DS41_ASM_MAIN_TINY_DECODE_MAX_M", "3"))
    except ValueError:
        mcap = 3
    if dcap <= 4 and mcap == 4:
        return

    try:
        import b12x.moe._shared.kernels.tiny_decode as _b12x_td
        _orig_td = getattr(_b12x_td, "_ds41_orig_tiny_decode_max_tokens", _b12x_td.tiny_decode_max_tokens)
        _b12x_td._ds41_orig_tiny_decode_max_tokens = _orig_td

        def _ds41_td_max(activation: str, num_experts: int | None = None) -> int:
            if os.environ.get("DS41_ASM_DSPARK_TINY_DECODE", "1") != "0" and activation == "silu" and num_experts is not None:
                if int(num_experts) == 128:
                    return int(os.environ.get("DS41_ASM_DSPARK_TINY_DECODE_MAX_M", "7"))
                return int(os.environ.get("DS41_ASM_MAIN_TINY_DECODE_MAX_M", "3"))
            return _orig_td(activation, num_experts)

        _b12x_td.tiny_decode_max_tokens = _ds41_td_max
        for _mod in list(sys.modules.values()):
            _d = getattr(_mod, "__dict__", None)
            if isinstance(_d, dict) and "tiny_decode_max_tokens" in _d and callable(_d["tiny_decode_max_tokens"]):
                _d["tiny_decode_max_tokens"] = _ds41_td_max
    except Exception:
        pass

    try:
        import b12x.moe.fused_moe._tuning as _tun
        if not getattr(_tun, "_ds41_m4a_lps_patched", False):
            _orig_lps = _tun._launch_parameter_space

            def _ds41_lps(launch_query, device):
                sp = _orig_lps(launch_query, device)
                max_m = int(os.environ.get("DS41_ASM_DSPARK_TINY_DECODE_MAX_M", "7"))
                if (
                    os.environ.get("DS41_ASM_DSPARK_TINY_DECODE", "1") != "0"
                    and getattr(launch_query, "num_experts", 0) == 128
                    and getattr(launch_query, "quant_mode", "") != "w4a16"
                    and getattr(launch_query, "activation", "") == "silu"
                    and 1 <= int(getattr(launch_query, "num_tokens", 0)) <= max_m
                    and not getattr(launch_query, "deterministic_output", False)
                    and not getattr(launch_query, "prequantized_input", False)
                ):
                    if isinstance(sp, dict):
                        d = dict(sp)
                        d["backend"] = ("micro",)
                        return d
                    return _tun.ParameterSpace.create(
                        sp.knobs,
                        predicates=sp.predicates + (lambda p: p["backend"] == "micro",),
                    )
                return sp

            _tun._launch_parameter_space = _ds41_lps
            _tun._ds41_m4a_lps_patched = True
    except Exception:
        pass

    try:
        import hyperflare_recipes.components.moe as _hmoe
        if not getattr(_hmoe, "_ds41_m4a_prequant_patched", False):
            _orig_preq = _hmoe._supports_prequant_mxfp8_tuning

            def _patched_preq(experts, source, *, activation_mode, has_route_inputs, a4_prefill, is_p8):
                max_m = int(os.environ.get("DS41_ASM_DSPARK_TINY_DECODE_MAX_M", "7"))
                if (
                    os.environ.get("DS41_ASM_DSPARK_TINY_DECODE", "1") != "0"
                    and getattr(experts, "num_experts", 0) == 128
                    and getattr(source, "ndim", 0) == 2
                    and int(source.shape[0]) <= max_m
                ):
                    return False
                return _orig_preq(
                    experts, source,
                    activation_mode=activation_mode,
                    has_route_inputs=has_route_inputs,
                    a4_prefill=a4_prefill,
                    is_p8=is_p8,
                )

            _hmoe._supports_prequant_mxfp8_tuning = _patched_preq
            _hmoe._ds41_m4a_prequant_patched = True
            for _mod in list(sys.modules.values()):
                _d = getattr(_mod, "__dict__", None)
                if isinstance(_d, dict) and "_supports_prequant_mxfp8_tuning" in _d and callable(_d["_supports_prequant_mxfp8_tuning"]):
                    _d["_supports_prequant_mxfp8_tuning"] = _patched_preq
    except Exception:
        pass

_ds41_apply_dspark_tiny_decode_patches()
