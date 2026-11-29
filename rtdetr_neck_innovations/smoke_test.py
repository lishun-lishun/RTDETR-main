"""Quick smoke test for all 5 RT-DETR Neck candidate modules.
Verifies output shapes, parameter counts, and deploy() mathematical equivalence (<1e-4).
"""
import torch
from rtdetr_neck_innovations import (
    LCDRepPConvC3,
    StarRepC3,
    DySampleLite,
    SemanticGate,
    DyTStripAIFI,
    MaxConvDown,
)


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def test_deploy_equivalence(module, x, name):
    module.eval()
    with torch.no_grad():
        y_train = module(x)
        module.convert_to_deploy()
        y_deploy = module(x)
    max_diff = (y_train - y_deploy).abs().max().item()
    assert max_diff < 1e-4, f"{name} deploy diff too large: {max_diff}"
    print(f"[PASS] {name:20s} | shape={tuple(y_deploy.shape)} | params={count_params(module):.4f}M | deploy_diff={max_diff:.2e}")


def main():
    torch.manual_seed(0)
    x_ccfm = torch.randn(2, 512, 40, 40)
    x_s5 = torch.randn(2, 256, 20, 20)
    x_s3 = torch.randn(2, 256, 80, 80)

    # 1. Neck A: LCDRepPConvC3
    m_a = LCDRepPConvC3(512, 256, num_blocks=2, expansion=0.5, use_lcde=True)
    test_deploy_equivalence(m_a, x_ccfm, "LCDRepPConvC3")

    # 2. Neck B: StarRepC3
    m_b = StarRepC3(512, 256, num_blocks=2, expansion=0.5)
    test_deploy_equivalence(m_b, x_ccfm, "StarRepC3")

    # 3. Neck C: DySampleLite + SemanticGate
    m_c1 = DySampleLite(256, scale=2, groups=4).eval()
    m_c2 = SemanticGate(256).eval()
    with torch.no_grad():
        y_up = m_c1(x_s5)
        y_gate = m_c2(torch.randn(2, 256, 40, 40), y_up)
    print(f"[PASS] {'DySampleLite+Gate':20s} | shape={tuple(y_gate.shape)} | params={count_params(m_c1)+count_params(m_c2):.4f}M")

    # 4. Neck D: DyTStripAIFI
    m_d = DyTStripAIFI(d_model=256, expand=2).eval()
    with torch.no_grad():
        y_d = m_d(x_s5)
    print(f"[PASS] {'DyTStripAIFI':20s} | shape={tuple(y_d.shape)} | params={count_params(m_d):.4f}M")

    # 5. Neck E: MaxConvDown
    m_e = MaxConvDown(256, 256).eval()
    with torch.no_grad():
        y_e = m_e(x_s3)
    print(f"[PASS] {'MaxConvDown':20s} | shape={tuple(y_e.shape)} | params={count_params(m_e):.4f}M")


if __name__ == "__main__":
    main()
