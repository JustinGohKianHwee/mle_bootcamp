def hit_rate_at_k(
    recommendations_by_user: dict[str, list[str]],
    targets_by_user: dict[str, str],
    k: int
) -> float:
    """
    Hit rate@k = percentage of users where target item is in top-k recommendations.
    """
    hits = 0
    total = 0
    for user_id, target in targets_by_user.items():
        top_k_user_recs = recommendations_by_user.get(user_id,[])[:k]
        if target in top_k_user_recs:
            hits += 1
        
        total += 1
    return hits / total if total > 0 else 0.0