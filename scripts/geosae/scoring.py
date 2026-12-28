"""Scores shared by the synthetic and real experiments."""

import torch


def average_precision_table(scores, labels, chunk=256):
    """Average precision of every feature as a detector of every label: (features, labels).

    scores: function(feature slice) -> (images, features), so that wide models needn't fit in memory at once,
    or a plain tensor. labels: (images, labels) bool.
    Average precision is the mean, over the true images, of the precision at that image's rank. An unrelated
    feature scores the label's base rate, and a perfect one scores 1.
    """
    labels = labels.float()
    ranks = torch.arange(1, len(labels) + 1, device=labels.device).float()[:, None]
    rows = []
    for block in scores.split(chunk, dim=1):
        # Most SAE strengths are exactly 0. Random tie-breaking gives those images chance-level order,
        # instead of whatever order the data happens to be in.
        shuffle = torch.randperm(len(labels), device=labels.device)
        order = shuffle[block[shuffle].argsort(dim=0, descending=True)]
        columns = []
        for label in labels.T:
            hits = label[order]
            columns.append((hits.cumsum(dim=0) / ranks * hits).sum(dim=0) / hits.sum(dim=0).clamp(min=1))
        rows.append(torch.stack(columns, dim=1))
    return torch.cat(rows)


def best_features(scores, labels, select):
    """For every label, pick the best feature on the `select` images and score it on the others.

    Picking and scoring on the same images would favor whichever model has more features to pick from.
    Returns (feature, average precision on unselected images), one per label.
    """
    chosen = average_precision_table(scores[select], labels[select]).argmax(dim=0)
    fresh = average_precision_table(scores[~select][:, chosen], labels[~select])
    return chosen, fresh.diagonal()


def intersection_over_union(first, second):
    """Column by column, for bool tensors of shape (images, sets)."""
    return (first & second).sum(0) / (first | second).sum(0).clamp(min=1)


def train_linear_probe(encodings, labels, steps=2000, batch_size=4096):
    """Supervised logistic regression on the encoding: roughly the best any single linear feature could do."""
    mean, scale = encodings.float().mean(0), encodings.float().std()
    probe = torch.nn.Linear(encodings.shape[1], labels.shape[1]).to(encodings.device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1, 0.02, steps)
    for _ in range(steps):
        rows = torch.randint(len(encodings), (batch_size,), device=encodings.device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(probe((encodings[rows].float() - mean) / scale), labels[rows].float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return lambda batch: probe((batch.float() - mean) / scale).detach()


@torch.no_grad()
def codes_in_batches(sae, encodings, after_topk, batch_size=8192):
    batches = []
    for batch in encodings.split(batch_size):
        activations = sae.activations(sae.normalize(batch.float()))
        if after_topk:
            strengths, indices = activations.topk(sae.k, dim=1)
            activations = torch.zeros_like(activations).scatter(1, indices, strengths)
        batches.append(activations)
    return torch.cat(batches)


@torch.no_grad()
def variance_explained(sae, encodings, batch_size=8192):
    error = total = 0.0
    for batch in encodings.split(batch_size):
        normalized = sae.normalize(batch.float())
        error += (sae.decode(*sae.encode(batch.float())) - normalized).square().sum().item()
        total += normalized.square().sum().item()
    return 1 - error / total
