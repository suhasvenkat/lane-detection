"""
Lovász-Softmax loss for segmentation — handles class imbalance better than
plain cross-entropy, especially for thin structures like lane markings.
"""
import torch
import torch.nn.functional as F


def lovasz_softmax(probas, labels, classes="present", per_image=False, ignore=None):
    if per_image:
        loss = torch.mean(
            torch.stack([_lovasz_softmax_flat(*_flatten_probas(p.unsqueeze(0), l.unsqueeze(0), ignore), classes=classes)
                         for p, l in zip(probas, labels)])
        )
    else:
        loss = _lovasz_softmax_flat(*_flatten_probas(probas, labels, ignore), classes=classes)
    return loss


def _lovasz_softmax_flat(probas, labels, classes="present"):
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes == "all" else torch.unique(labels).tolist()
    for c in class_to_sum:
        fg = (labels == c).float()
        if fg.sum() == 0 and classes == "present":
            continue
        errors = (fg - probas[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    return torch.mean(torch.stack(losses)) if losses else probas.sum() * 0


def _lovasz_grad(gt_sorted):
    p = gt_sorted.size(0)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def _flatten_probas(probas, labels, ignore=None):
    B, C, H, W = probas.size()
    probas = F.softmax(probas, dim=1)
    probas = probas.permute(0, 2, 3, 1).reshape(-1, C)
    labels = labels.reshape(-1)
    if ignore is not None:
        valid = labels != ignore
        probas = probas[valid]
        labels = labels[valid]
    return probas, labels


class LaneLoss(torch.nn.Module):
    """Combined CE + Lovász for lane segmentation."""
    def __init__(self, num_classes=5, lovasz_weight=0.5, ignore_index=255):
        super().__init__()
        self.ce = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.lw = lovasz_weight
        self.ignore = ignore_index

    def forward(self, logits, targets):
        h, w = targets.shape[-2:]
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits, (h, w), mode="bilinear", align_corners=False)
        ce_loss = self.ce(logits, targets)
        lv_loss = lovasz_softmax(logits, targets, ignore=self.ignore)
        return ce_loss + self.lw * lv_loss
