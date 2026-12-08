"""Range-aware metrics adapted from the VUS project.

Upstream: https://github.com/TheDatumOrg/VUS (vus/utils/metrics.py)
VUS declares Apache-2.0 in its package metadata. See NOTICE.md and
third_party/licenses/Apache-2.0.txt. Local adaptation retains the metric
algorithm and removes unused experiment-specific utilities.
"""

import numpy as np


class RangeAwareMetricor:
    """
    Minimal local implementation of AUC-ROC, Range-AUC, and VUS metrics.
    Adapted from the official VUS package implementation so the repository
    does not depend on the full external package at evaluation time.
    """

    def range_convers_new(self, label):
        ranges = []
        index = 0
        end = 0
        while end < len(label):
            while index < len(label) and label[index] == 0:
                index += 1
            if index >= len(label):
                break

            end = index + 1
            while end < len(label) and label[end] != 0:
                end += 1
            ranges.append((index, end - 1))
            index = end
        return ranges

    def extend_positive_range(self, label, window):
        extended = label.copy().astype(float)
        ranges = self.range_convers_new(extended)
        length = len(extended)
        for start, end in ranges:
            right = np.arange(end + 1, min(end + window // 2 + 1, length))
            extended[right] += np.sqrt(1 - (right - end) / window)

            left = np.arange(max(start - window // 2, 0), start)
            extended[left] += np.sqrt(1 - (start - left) / window)

        return np.minimum(np.ones(length), extended)

    def tpr_fpr_range_auc(self, labels, pred, positives, segments):
        product = labels * pred
        true_positive = np.sum(product)

        positive_mass = (positives + np.sum(labels)) / 2.0
        recall = min(true_positive / positive_mass, 1.0)

        existence = 0
        for start, end in segments:
            if np.sum(product[start:end + 1]) > 0:
                existence += 1
        existence_ratio = existence / len(segments)

        true_positive_rate = recall * existence_ratio
        false_positive = np.sum(pred) - true_positive
        negative_mass = len(labels) - positive_mass
        false_positive_rate = false_positive / negative_mass
        precision = true_positive / np.sum(pred)
        return true_positive_rate, false_positive_rate, precision

    def range_auc(self, labels, score, window, num_thresholds=250):
        labels = np.asarray(labels).astype(int)
        score = np.asarray(score).astype(float)
        if np.sum(labels) == 0:
            return float('nan'), float('nan')

        sorted_scores = -np.sort(-score)
        positives = np.sum(labels)
        labels_extended = self.extend_positive_range(labels, window=window)
        segments = self.range_convers_new(labels_extended)

        tf_points = np.zeros((num_thresholds + 2, 2), dtype=float)
        precision_points = np.ones(num_thresholds + 1, dtype=float)

        point_index = 0
        for threshold_index in np.linspace(0, len(score) - 1, num_thresholds).astype(int):
            threshold = sorted_scores[threshold_index]
            pred = score >= threshold
            tpr, fpr, precision = self.tpr_fpr_range_auc(labels_extended, pred, positives, segments)
            point_index += 1
            tf_points[point_index] = [tpr, fpr]
            precision_points[point_index] = precision

        tf_points[point_index + 1] = [1.0, 1.0]

        roc_width = tf_points[1:, 1] - tf_points[:-1, 1]
        roc_height = (tf_points[1:, 0] + tf_points[:-1, 0]) / 2.0
        range_auc_roc = float(np.dot(roc_width, roc_height))

        pr_width = tf_points[1:-1, 0] - tf_points[:-2, 0]
        pr_height = (precision_points[1:] + precision_points[:-1]) / 2.0
        range_auc_pr = float(np.dot(pr_width, pr_height))
        return range_auc_roc, range_auc_pr

    def new_sequence(self, label, original_sequences, window):
        start = max(original_sequences[0][0] - window // 2, 0)
        sequences = []
        for idx in range(len(original_sequences) - 1):
            current = original_sequences[idx]
            nxt = original_sequences[idx + 1]
            if current[1] + window // 2 < nxt[0] - window // 2:
                sequences.append((start, current[1] + window // 2))
                start = nxt[0] - window // 2
        sequences.append((start, min(original_sequences[-1][1] + window // 2, len(label) - 1)))
        return sequences

    def sequencing(self, label, original_sequences, window):
        sequenced = label.copy().astype(float)
        length = len(sequenced)
        for start, end in original_sequences:
            right = np.arange(end + 1, min(end + window // 2 + 1, length))
            sequenced[right] += np.sqrt(1 - (right - end) / window)

            left = np.arange(max(start - window // 2, 0), start)
            sequenced[left] += np.sqrt(1 - (start - left) / window)

        return np.minimum(np.ones(length), sequenced)

    def range_auc_volume_opt(self, labels_original, score, window_size, num_thresholds=250):
        labels_original = np.asarray(labels_original).astype(int)
        score = np.asarray(score).astype(float)
        if np.sum(labels_original) == 0:
            return float('nan'), float('nan')

        positives = np.sum(labels_original)
        original_sequences = self.range_convers_new(labels_original)
        support_sequences = self.new_sequence(labels_original, original_sequences, window_size)
        sorted_scores = -np.sort(-score)

        auc_values = np.zeros(window_size + 1, dtype=float)
        ap_values = np.zeros(window_size + 1, dtype=float)

        predicted_counts = np.zeros(num_thresholds, dtype=float)
        for score_index, threshold_index in enumerate(np.linspace(0, len(score) - 1, num_thresholds).astype(int)):
            threshold = sorted_scores[threshold_index]
            predicted_counts[score_index] = np.sum(score >= threshold)

        for window in range(window_size + 1):
            labels_extended = self.sequencing(labels_original, original_sequences, window)
            extended_sequences = self.new_sequence(labels_extended, original_sequences, window)

            tf_points = np.zeros((num_thresholds + 2, 2), dtype=float)
            precision_points = np.ones(num_thresholds + 1, dtype=float)

            point_index = 0
            for threshold_index in np.linspace(0, len(score) - 1, num_thresholds).astype(int):
                threshold = sorted_scores[threshold_index]
                pred = score >= threshold
                labels = labels_extended.copy()
                existence = 0

                for start, end in extended_sequences:
                    labels[start:end + 1] = labels_extended[start:end + 1] * pred[start:end + 1]
                    if (pred[start:end + 1] > 0).any():
                        existence += 1

                for start, end in original_sequences:
                    labels[start:end + 1] = 1

                true_positive = 0.0
                label_mass = 0.0
                for start, end in support_sequences:
                    true_positive += np.dot(labels[start:end + 1], pred[start:end + 1])
                    label_mass += np.sum(labels[start:end + 1])

                false_positive = predicted_counts[point_index] - true_positive
                existence_ratio = existence / len(extended_sequences)
                positive_mass = (positives + label_mass) / 2.0
                recall = min(true_positive / positive_mass, 1.0)

                true_positive_rate = recall * existence_ratio
                negative_mass = len(labels) - positive_mass
                false_positive_rate = false_positive / negative_mass
                precision = true_positive / predicted_counts[point_index]

                point_index += 1
                tf_points[point_index] = [true_positive_rate, false_positive_rate]
                precision_points[point_index] = precision

            tf_points[point_index + 1] = [1.0, 1.0]

            roc_width = tf_points[1:, 1] - tf_points[:-1, 1]
            roc_height = (tf_points[1:, 0] + tf_points[:-1, 0]) / 2.0
            auc_values[window] = np.dot(roc_width, roc_height)

            pr_width = tf_points[1:-1, 0] - tf_points[:-2, 0]
            pr_height = precision_points[1:]
            ap_values[window] = np.dot(pr_width, pr_height)

        return float(np.mean(auc_values)), float(np.mean(ap_values))

