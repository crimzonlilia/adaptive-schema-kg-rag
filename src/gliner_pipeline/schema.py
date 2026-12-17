"""
schema.py — Seed entity types and relation labels for the Adaptive Schema pipeline.

The schema starts from a fixed set of entity types and relations, and can be
dynamically expanded via clustering (see schema_expander.py).

Current: 15 entity types, 55 seed relations (3 noisy family relations removed).
"""

import json
import os
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Entity labels with descriptions (improves GLiNER2 accuracy)
# ---------------------------------------------------------------------------
ENTITY_LABELS: Dict[str, str] = {
    "person": "Names of people, historical figures, politicians, athletes, artists, or individuals",
    "organization": "Companies, institutions, agencies, political parties, sports teams, bands",
    "location": "Cities, countries, states, regions, continents, geographic places, addresses",
    "date": "Specific dates, years, decades, centuries, time periods (e.g. '1990', 'March 2024', '19th century')",
    "event": "Named events, wars, battles, elections, ceremonies, festivals, tournaments",
    "work_of_art": "Books, songs, films, paintings, albums, TV shows, plays, poems",
    "product": "Commercial products, devices, software, vehicles, weapons",
    "law": "Laws, acts, treaties, constitutional amendments, legal documents",
    "language": "Natural languages, programming languages, dialects",
    "nationality": "Nationalities, ethnic groups, citizenships (e.g. 'American', 'French')",
    "quantity": "Numerical quantities, measurements, distances, percentages, monetary amounts",
    "time": "Times of day, durations (e.g. '2 PM', '3 hours', 'morning')",
    "scientific_term": "Scientific concepts, species, chemical compounds, diseases, theories",
    "title": "Titles, ranks, positions, roles (e.g. 'President', 'CEO', 'Prime Minister')",
    "misc": "Other named entities not covered by above categories",
}

# ---------------------------------------------------------------------------
# Seed relation labels with descriptions (58 relations)
# ---------------------------------------------------------------------------
SEED_RELATION_LABELS: Dict[str, str] = {
    # === Person–Location ===
    "born_in": "Birthplace relationship where person was born in a location",
    "died_in": "Place of death where person died in a location",
    "lived_in": "Residence relationship where person lived or resides in a location",
    "buried_in": "Burial place where person is interred",

    # === Person–Organization ===
    "member_of": "Membership where person belongs to organization, party, or group",
    "employed_by": "Employment where person works for an organization",
    "educated_at": "Education where person studied at an institution",
    "affiliated_with": "Affiliation where person is associated with an organization",
    "founded_by": "Founding where person or group created an organization or entity",

    # === Person–Person ===
    # NOTE: spouse_of, parent_of, sibling_of REMOVED — GLiNER2 over-generalizes
    # co-occurrence as family ties (e.g. "Messi spouse_of Fabregas").
    "child_of": "Child-parent relationship",
    "influenced_by": "Intellectual or artistic influence from one person to another",
    "inspired_by": "Creative or motivational inspiration from one entity to another",
    "succeeded_by": "Succession where one person follows another in a role",
    "preceded_by": "Predecessor relationship where one person came before another in a role",

    # === Person–Role/Title ===
    "served_as": "Role where person served in a position or title",
    "appointed_as": "Appointment to a position or role",
    "elected_in": "Election where person was elected in an event or year",
    "commanded": "Military or organizational command relationship",

    # === Organization–Location ===
    "headquarters_in": "Headquarters location of an organization",
    "located_in": "Geographic containment where entity is physically in a location",

    # === Organization–Person ===
    "ceo_of": "Chief executive relationship",
    "president_of": "Presidential leadership of an organization or country",
    "mayor_of": "Mayoral leadership of a city",
    "governor_of": "Gubernatorial leadership of a state or province",

    # === Organization–Organization ===
    "ally_of": "Alliance between organizations, countries, or groups",
    "enemy_of": "Adversarial relationship between entities",
    "subsidiary_of": "Corporate subsidiary relationship",
    "merged_with": "Merger between organizations",

    # === Location–Location ===
    "capital_of": "Capital city of a country or region",
    "part_of": "Part-whole relationship (e.g. city part of country)",
    "continent_of": "Continent where a country is located",
    "country_of": "Country where a smaller entity is located",
    "state_of": "State or province where an entity is located",
    "city_of": "City where an entity is located",
    "borders": "Geographic border between locations",

    # === Location–Misc ===
    "currency_of": "Official currency of a country",
    "language_spoken": "Language spoken in a location or by a person",
    "religion": "Religious affiliation",
    "nationality": "Nationality of a person",

    # === Creative Works ===
    "author_of": "Authorship where person wrote a work",
    "wrote": "Writing relationship (alias for author_of)",
    "directed": "Direction where person directed a film, play, etc.",
    "composed_by": "Musical composition by a person",
    "produced_by": "Production relationship",
    "performed_in": "Performance in a show, film, event, or play",
    "published_in": "Publication in a journal, newspaper, or venue",
    "released_in": "Release of a product, album, film in a year or location",

    # === Events ===
    "fought_in": "Participation in a war, battle, or military conflict",
    "participated_in": "General participation in an event",
    "competed_in": "Competition in a sports event or tournament",
    "represented": "Representation of a country, team, or group in an event",

    # === Sports ===
    "signed_with": "Sports contract signing with a team",
    "drafted_by": "Sports draft selection by a team",
    "traded_to": "Sports trade to another team",

    # === Discovery/Invention ===
    "discovered_by": "Scientific or geographic discovery",
    "invented_by": "Invention or creation of something new",
    "named_after": "Naming origin where entity is named after another",

    # === Awards/Recognition ===
    "awarded": "Award or prize given to a person or entity",
    "defeated": "Victory or defeat in competition, war, or election",
}


def get_all_entity_labels() -> Dict[str, str]:
    """Return the full entity label dictionary."""
    return ENTITY_LABELS.copy()


def get_all_relation_labels() -> Dict[str, str]:
    """Return the full seed relation label dictionary."""
    return SEED_RELATION_LABELS.copy()


def get_entity_label_names() -> List[str]:
    """Return just the entity type names (without descriptions)."""
    return list(ENTITY_LABELS.keys())


def get_relation_label_names() -> List[str]:
    """Return just the relation names (without descriptions)."""
    return list(SEED_RELATION_LABELS.keys())


def load_schema(path: str) -> Optional[Dict]:
    """Load an expanded schema from a JSON file."""
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_schema(schema: Dict, path: str):
    """Save a schema dictionary to a JSON file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)


def build_full_schema(expanded_path: Optional[str] = None, clean: bool = True) -> Dict:
    """
    Build the complete schema dict used for extraction.

    If expanded_path is provided and the file exists, merge expanded relations
    into the seed schema. If clean=True, noisy relations are filtered and
    semantically similar ones are clustered before merging.

    Returns:
        {
            "entity_labels": {...},
            "relation_labels": {...}
        }
    """
    import logging
    _logger = logging.getLogger(__name__)

    entity_labels = get_all_entity_labels()
    relation_labels = get_all_relation_labels()

    if expanded_path:
        expanded = load_schema(expanded_path)
        if expanded and "relation_labels" in expanded:
            expanded_rels = expanded["relation_labels"]

            if clean and expanded_rels:
                from .relation_cleaner import RelationCleaner
                cleaner = RelationCleaner()
                cleaned, stats = cleaner.clean(expanded_rels)
                _logger.info(
                    f"Cleaned expanded schema: {stats['original']} → {stats['cleaned']} relations kept."
                )
                relation_labels.update(cleaned)
            else:
                relation_labels.update(expanded_rels)

    return {
        "entity_labels": entity_labels,
        "relation_labels": relation_labels,
    }
