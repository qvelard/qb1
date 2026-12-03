"""The ``qb1`` Collection on the Hugging Face Hub, grouping its datasets and models."""

from __future__ import annotations

from huggingface_hub import HfApi

from qb1.hub import DEFAULT_ORG

COLLECTION_TITLE = "qb1"
COLLECTION_DESCRIPTION = "Quadruped locomotion, navigation and world models: datasets and checkpoints."


def ensure_collection(
    items: list[tuple[str, str]],
    *,
    namespace: str = DEFAULT_ORG,
    title: str = COLLECTION_TITLE,
    private: bool = True,
) -> str:
    """Create the collection if needed and add ``items`` (``(repo_id, "dataset" | "model")``). Idempotent.

    Returns the collection slug.
    """
    api = HfApi()
    existing = next((c for c in api.list_collections(owner=namespace, limit=100) if c.title == title), None)
    collection = existing or api.create_collection(
        title, namespace=namespace, description=COLLECTION_DESCRIPTION, private=private, exists_ok=True
    )
    for repo_id, kind in items:
        api.add_collection_item(collection.slug, repo_id, kind, exists_ok=True)  # type: ignore[arg-type]
    return collection.slug
