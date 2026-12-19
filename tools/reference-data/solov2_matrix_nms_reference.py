import torch
def matrix_nms(seg_masks, cate_labels, cate_scores, kernel='gaussian', sigma=2.0, sum_masks=None):
    n_samples = len(cate_labels)
    if sum_masks is None: sum_masks = seg_masks.sum((1, 2)).float()
    seg_masks = seg_masks.reshape(n_samples, -1).float()
    inter_matrix = torch.mm(seg_masks, seg_masks.transpose(1, 0))
    sum_masks_x = sum_masks.expand(n_samples, n_samples)
    iou_matrix = (inter_matrix / (sum_masks_x + sum_masks_x.transpose(1, 0) - inter_matrix)).triu(diagonal=1)
    cate_labels_x = cate_labels.expand(n_samples, n_samples)
    label_matrix = (cate_labels_x == cate_labels_x.transpose(1, 0)).float().triu(diagonal=1)
    compensate_iou, _ = (iou_matrix * label_matrix).max(0)
    compensate_iou = compensate_iou.expand(n_samples, n_samples).transpose(1, 0)
    decay_iou = iou_matrix * label_matrix
    decay_matrix = torch.exp(-1 * sigma * (decay_iou ** 2))
    compensate_matrix = torch.exp(-1 * sigma * (compensate_iou ** 2))
    decay_coefficient, _ = (decay_matrix / compensate_matrix).min(0)
    return cate_scores * decay_coefficient
m = torch.zeros(5, 16, 16, dtype=torch.float64)
m[0, 0:8, 0:8] = 1
m[1, 0:8, 2:10] = 1
m[2, 4:12, 4:12] = 1
m[3, 10:16, 10:16] = 1
m[4, 0:8, 1:9] = 1
labels = torch.tensor([0, 0, 0, 0, 1])
scores = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5], dtype=torch.float64)
print(repr(matrix_nms(m, labels, scores).tolist()))
