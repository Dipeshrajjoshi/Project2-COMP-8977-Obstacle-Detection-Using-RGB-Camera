from typing import Dict, Any, Tuple, List
from collections import Counter
from config import Config
from utils import map_imagenet_to_coco

class VotingEngine:
    """
    Implements majority voting and weighted confidence fallback decision logic.
    Integrates primary YOLO predictions with MobileNetV3, EfficientNet-B0,
    and SqueezeNet outputs.
    """
    def __init__(self):
        self.weights = Config.VOTING_WEIGHTS

    def vote(self, 
             yolo_pred: Dict[str, Any], 
             fallback_preds: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Determines the final label from YOLO and secondary predictions using
        majority voting and weighted confidence resolution.
        
        Args:
            yolo_pred: Dict containing {"label": str, "confidence": float}
            fallback_preds: Dict of predictions from fallback models:
                {
                    "mobilenet": {"label": str, "confidence": float},
                    "efficientnet": {"label": str, "confidence": float},
                    "squeezenet": {"label": str, "confidence": float}
                }
                
        Returns:
            Dict[str, Any]: Detailed voting outcome containing:
                - "final_label": str (The decided label)
                - "decision_source": str (Reason code: "Majority Voting (X/4)", "Weighted Tie-breaker", etc.)
                - "matched_models": List[str] (List of models that agreed with the final label)
                - "statistics": Dict (Vote counts and weighted confidence scores)
        """
        # 1. Gather all predictions and map them to COCO space
        yolo_lbl = yolo_pred["label"]
        yolo_conf = yolo_pred["confidence"]
        
        mnet_lbl = map_imagenet_to_coco(fallback_preds["mobilenet"]["label"])
        mnet_conf = fallback_preds["mobilenet"]["confidence"]
        
        effnet_lbl = map_imagenet_to_coco(fallback_preds["efficientnet"]["label"])
        effnet_conf = fallback_preds["efficientnet"]["confidence"]
        
        snet_lbl = map_imagenet_to_coco(fallback_preds["squeezenet"]["label"])
        snet_conf = fallback_preds["squeezenet"]["confidence"]

        # Track models and their mapped predictions
        model_predictions = {
            "yolo": (yolo_lbl, yolo_conf),
            "mobilenet": (mnet_lbl, mnet_conf),
            "efficientnet": (effnet_lbl, effnet_conf),
            "squeezenet": (snet_lbl, snet_conf)
        }

        # 2. Count votes for mapped labels
        votes = [yolo_lbl, mnet_lbl, effnet_lbl, snet_lbl]
        vote_counts = Counter(votes)
        
        # 3. Calculate weighted confidence scores
        # Formula: Score(Class) = Sum(ModelWeight * ModelConfidence) for each model predicting that Class
        weighted_scores = {}
        for model_name, (label, conf) in model_predictions.items():
            weight = self.weights.get(model_name, 0.0)
            score_contribution = weight * conf
            weighted_scores[label] = weighted_scores.get(label, 0.0) + score_contribution

        # 4. Apply voting logic
        most_common = vote_counts.most_common()
        max_votes = most_common[0][1]
        
        # Check if there is a single label with the maximum number of votes
        candidates_with_max_votes = [label for label, count in most_common if count == max_votes]
        
        decision_source = ""
        final_label = ""
        
        if len(candidates_with_max_votes) == 1 and max_votes >= 2:
            # Clear majority winner (e.g. 3/4 or 2/4 with no ties)
            final_label = candidates_with_max_votes[0]
            decision_source = f"Majority Voting ({max_votes}/4)"
        else:
            # We have a tie (e.g., two classes with 2 votes each, or all four classes are different)
            # Resolve using weighted confidence scores
            # Select class with highest weighted confidence score
            final_label = max(weighted_scores, key=weighted_scores.get)
            if max_votes == 1:
                decision_source = "Weighted Voting (All Different)"
            else:
                decision_source = "Weighted Voting (Tie-breaker)"

        # 5. List models that agreed with the final label
        matched_models = []
        for model_name, (label, _) in model_predictions.items():
            if label == final_label:
                matched_models.append(model_name)

        return {
            "final_label": final_label,
            "decision_source": decision_source,
            "matched_models": matched_models,
            "statistics": {
                "vote_counts": dict(vote_counts),
                "weighted_scores": {k: float(f"{v:.4f}") for k, v in weighted_scores.items()}
            },
            "mapped_predictions": {
                "yolo": {"label": yolo_lbl, "confidence": yolo_conf},
                "mobilenet": {"label": mnet_lbl, "confidence": mnet_conf},
                "efficientnet": {"label": effnet_lbl, "confidence": effnet_conf},
                "squeezenet": {"label": snet_lbl, "confidence": snet_conf}
            }
        }
