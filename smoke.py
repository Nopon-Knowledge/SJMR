"""Quick CPU checks on controlled feature gates and synthetic detections."""

import torch
from PIL import Image

from detector import RegionalDetector
from predict import letterbox, original_boxes
from supervision import Replay


def main():
    torch.manual_seed(43)
    torch.set_num_threads(1)
    model = RegionalDetector().eval()
    image = torch.rand(1, 3, 160, 160)
    batch = {
        "img": image,
        "batch_idx": torch.tensor([0]),
        "cls": torch.tensor([[0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]),
    }
    with torch.no_grad():
        controller = model.controller
        for head, bias in [
            (controller.router, -1),
            (controller.single, -1),
            (controller.pair, 1),
        ]:
            head[-1].weight.zero_()
            head[-1].bias.fill_(bias)
        predictions, actions = model(image)
        assert actions == [[[0, 1]]]
        # A zero-initialized shallow branch must preserve the base detector exactly.
        torch.testing.assert_close(predictions[0], model.base(image)[0])
        replay = Replay(model, batch)
        h = controller.describe(replay.features)[0]
        assert controller.restore(h, cap=1)[1] == []
        assert controller.restore(h, threshold=1)[1] == []
        assert controller.restore(h, allow_pair=False)[1] == []
        a = controller.initial_gains(h)
        edges = controller.eligible_edges(a)
        assert edges.shape == (180, 2)
        torch.testing.assert_close(
            controller.pair_features(h, a, a, edges),
            controller.pair_features(h, a, a, edges.flip([1])),
        )
        # Exercise nonzero shallow features and compare to a fresh assignment
        # evaluated at exactly the same prediction.
        model.shallow.weight.normal_(0, 0.01)
        p = replay.prediction(a)
        target = replay.targets(p)
        torch.testing.assert_close(
            replay.value(p, target), replay.loss(p, batch)[0].sum()
        )
        record = replay.pair_record()
        assert record[-1].shape == (32,) and record[-1].isfinite().all()

    for size in [(1001, 333), (203, 501)]:
        _, transform = letterbox(Image.new("RGB", size))
        left, top, sx, sy = transform
        full_box = torch.tensor(
            [[left, top, left + size[0] * sx, top + size[1] * sy, 0.8, 0.0]]
        )
        expected = torch.tensor([[0.0, 0.0, *size, 0.8, 0.0]])
        torch.testing.assert_close(original_boxes(full_box, transform, size), expected)
    print(
        "Passed detector parity, policy, fixed-target replay and box coordinate checks."
    )


if __name__ == "__main__":
    main()
