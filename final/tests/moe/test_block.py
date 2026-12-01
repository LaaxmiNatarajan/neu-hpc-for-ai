
import torch
from transformers import AutoConfig

from transformers.models.qwen3_moe import modeling_qwen3_moe as hf_moe

from moe.config import Qwen3MoEConfig
from moe.block import Qwen3MoEBlockReference


def test_moe_block_matches_huggingface():

    torch.manual_seed(42)

    hf_config = AutoConfig.from_pretrained("Qwen/Qwen3-30B-A3B")

    # Use the real model configuration.
    config = Qwen3MoEConfig.from_huggingface(hf_config)

    config.validate()

    # Create small random test inputs.
    batch_size = 2
    sequence_length = 4

    hidden_states = torch.randn(
        batch_size,
        sequence_length,
        config.hidden_size,
        dtype=torch.float32,
    )

    # Initialize an HF block.
    hf_block = hf_moe.Qwen3MoeSparseMoeBlock(hf_config)
    hf_block.eval()

    # Initialize router and expert weights for meaningful testing.
    torch.nn.init.normal_(hf_block.gate.weight, mean=0.0, std=0.02)
    torch.nn.init.normal_(hf_block.experts.gate_up_proj, mean=0.0, std=0.02)
    torch.nn.init.normal_(hf_block.experts.down_proj, mean=0.0, std=0.02)

    # Initialize our reference block.
    reference_block = Qwen3MoEBlockReference(config)
    reference_block.eval()

    # Copy identical weights.
    reference_block.load_huggingface_weights(hf_block)

    # Compare outputs.
    with torch.no_grad():
        expected = hf_block(hidden_states)
        actual = reference_block(hidden_states)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-5,
    )

    print("Hugging Face MoE block comparison: PASS")
    print("Output shape:", tuple(actual.shape))
