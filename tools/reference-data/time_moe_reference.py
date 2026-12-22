"""Reference values for Time-MoE from the code released with Maple728/TimeMoE-50M, in float64 with small random weights.

--time-moe is a directory with configuration_time_moe.py, modeling_time_moe.py and ts_generation_mixin.py of that repository
(commit 446753ee48). As in the authors' example the caller normalizes the history. The forecast's horizon of 13 takes the heads
of 8, 4, and 1 values in turn. Needs torch and transformers 4.40.1.
Default: verify; --write: regenerate ReferenceData/time_moe{,_dense}_reference.{json,safetensors}.
"""
import torch

from _official import package, randomize, run, snapshot, step, values

HORIZONS = [1, 4, 8]


def compute(args):
    configuration, modeling = package("official_time_moe", args.time_moe, "configuration_time_moe", "modeling_time_moe")
    t = torch.arange(13.0)
    series = torch.stack([torch.sin(0.7 * t) + 0.1 * t, torch.cos(0.4 * t) - 0.05 * t])
    out, checkpoints = {"series": values(series)}, {}
    for suffix, dense in (("", False), ("_dense", True)):
        config = configuration.TimeMoeConfig(
            input_size=1, hidden_size=8, intermediate_size=12, horizon_lengths=list(HORIZONS), num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
            use_dense=dense, apply_aux_loss=not dense, router_aux_loss_factor=0.02)
        config._attn_implementation = "eager"
        model = modeling.TimeMoeForPrediction(config).double().eval()
        randomize(model)
        checkpoints[suffix] = snapshot(model.state_dict())
        inputs, labels = series[:, :12], series[:, 1:]
        case = {}
        with torch.no_grad():
            result = model.model(input_ids=inputs[..., None], return_dict=True)
            hidden = result.last_hidden_state
            case.update(hidden=values(hidden), predictions=[values(head(hidden)) for head in model.lm_heads])
            if not dense:
                case["router_logits"] = [values(logits) for logits in result.router_logits]
                case["router_loss"] = float(modeling.load_balancing_loss_func(result.router_logits, top_k=2, num_experts=4))
            history = 5.0 + 3.0 * inputs
            mean, deviation = history.mean(-1, keepdim=True), history.std(-1, keepdim=True)
            for name, cached in (("forecast", True), ("forecast_without_cache", False)):
                generated = model.generate((history - mean) / deviation, max_new_tokens=13, use_cache=cached)
                assert generated.shape[1] == 25, generated.shape
                case[name] = values(generated[:, -13:].reshape(2, 13) * deviation + mean)
        case["history"] = values(history)

        def loss():
            return model(input_ids=inputs[..., None], labels=labels.clone(), loss_masks=torch.ones(2, 12), return_dict=True).loss

        case["loss"], case["loss_after_sgd"] = step(model, loss, 0.1)
        out["dense" if dense else "experts"] = case
    return out, checkpoints


if __name__ == "__main__":
    run(__doc__, "time_moe", compute, ("--time-moe", "directory with the released Time-MoE files"))
