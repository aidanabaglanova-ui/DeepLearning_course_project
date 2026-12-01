import pytest
import torch
import torch.nn.functional as F

from lcc_fas.losses import BinaryFocalLoss, make_loss
from lcc_fas.models import CustomCNN, build_model, count_parameters


def test_focal_with_gamma_zero_equals_weighted_bce():
    logits = torch.tensor([2.0, -1.0, 0.5, -3.0])
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    focal = BinaryFocalLoss(pos_weight=0.25, gamma=0)(logits, targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    expected = (bce * torch.tensor([0.25, 1.0, 0.25, 1.0])).mean()
    assert focal.item() == pytest.approx(expected.item(), rel=1e-6)


def test_focal_down_weights_easy_examples():
    loss = BinaryFocalLoss(pos_weight=1.0, gamma=2)
    easy = loss(torch.tensor([6.0]), torch.tensor([1.0]))
    hard = loss(torch.tensor([-1.0]), torch.tensor([1.0]))
    assert easy < hard
    assert easy.item() >= 0


def test_focal_loss_has_gradient():
    logits = torch.zeros(3, requires_grad=True)
    BinaryFocalLoss(0.5)(logits, torch.tensor([1.0, 0.0, 1.0])).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_make_loss_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_loss("mse", 1.0)


def test_custom_cnn_output_shape_and_size():
    model = CustomCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2,)
    assert 300_000 < count_parameters(model) < 330_000


@pytest.mark.parametrize("name", ["resnet18", "mobilenet_v3_large", "efficientnet_b0"])
def test_torchvision_models_have_single_logit(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 224, 224))
    assert out.reshape(-1).shape == (1,)


def test_unknown_architecture():
    with pytest.raises(ValueError):
        build_model("vgg16")
