from collections import defaultdict
import random


def make_split(train, seed=42, validation_fraction=0.2):
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Seed must be an integer")
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    if not train:
        raise ValueError("Cannot split empty training data")
    groups = defaultdict(list)
    categories = {}
    query_ids = [record["query_id"] for record in train]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")
    for record in train:
        item_id = record["item_id"]
        category = record["category_path"]
        if item_id in categories and categories[item_id] != category:
            raise ValueError("Conflicting categories within an item group")
        categories[item_id] = category
        groups[item_id].append(record["query_id"])
    strata = defaultdict(list)
    for item_id, category in categories.items():
        strata[category].append(item_id)
    rng = random.Random(seed)
    validation_items = set()
    for category in sorted(strata):
        items = sorted(strata[category])
        rng.shuffle(items)
        n_validation = max(1, min(len(items) - 1, round(len(items) * validation_fraction))) if len(items) > 1 else 0
        validation_items.update(items[:n_validation])
    training_ids = sorted(query_id for item_id, ids in groups.items() if item_id not in validation_items for query_id in ids)
    validation_ids = sorted(query_id for item_id, ids in groups.items() if item_id in validation_items for query_id in ids)
    training_items = set(groups) - validation_items
    if set(training_ids) & set(validation_ids) or training_items & validation_items:
        raise ValueError("Split overlap detected")
    return {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "method": "category_stratified_item_groups_v1",
        "train_query_ids": training_ids,
        "validation_query_ids": validation_ids,
        "train_item_count": len(training_items),
        "validation_item_count": len(validation_items),
    }
