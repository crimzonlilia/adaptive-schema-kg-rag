import re
from typing import Dict, Tuple


class RelationCleaner:
    def __init__(self, min_count: int = 5):
        """
        Args:
            min_count: Minimum corpus occurrence count for discovered relations.
                       Only applies to relations that have a count in their description.
                       Seed schema relations (no count) are always passed through.
        """
        self.min_count = min_count

        self.blacklist = {
            "is_a", "was_a", "are_a",
            "is", "was", "are",
            "according_to", "based_on", "due_to",
            "during", "after", "before",
            "he", "she", "it", "they", "the", "and", "but", "also",
            "one_of",   # too generic
            "s_of",     # noise artifact
            "along_with",   # too vague
            "out_of",       # too generic
        }

        # Named-entity noise: very specific relation names that encode a named entity
        self.named_entity_noise = {
            "in_quebec_in", "pennsylvania_in", "henrique_duke_of",
            "anna_of", "magdalena_augusta_of", "james_iii_of",
            "natasha_romanova_in", "of_senate_of", "film_saint_in",
            "goss_stadium_at", "rangers_tales_of", "cornell_journal_of",
            "portsmouth_post_of", "g_city_of", "film_diary_of",
            "ski_club_of", "supply_sanitation_in", "company_founded_in",
            "of_japan_in", "ist_writer_of", "living_working_in",
        }

    def _extract_count(self, description: str) -> int:
        """Extract count from a description like 'Discovered relation (count=42). ...'"""
        match = re.search(r'count=(\d+)', description)
        if match:
            return int(match.group(1))
        return -1  # No count → it's a seed relation, always keep

    def is_valid(self, name: str, description: str = "") -> bool:
        # No digits
        if any(c.isdigit() for c in name):
            return False

        # Too short
        if len(name) < 2:
            return False

        # Too long → sentence fragment (> 5 tokens)
        parts = name.split("_")
        if len(parts) > 5:
            return False

        # Pronoun / sentence-like junk
        if name.startswith(("he_", "she_", "it_", "they_", "the_")):
            return False

        # Blacklist
        if name in self.blacklist:
            return False

        # Named-entity noise
        if name in self.named_entity_noise:
            return False

        # Count-based threshold for discovered relations
        count = self._extract_count(description)
        if count != -1 and count < self.min_count:
            return False

        return True

    def normalize(self, name: str) -> str:
        name = name.lower()
        name = re.sub(r'[^a-z0-9_]', '', name)
        name = name.strip('_')
        return name

    def clean(self, relations: Dict[str, str]) -> Tuple[Dict[str, str], Dict]:
        original = len(relations)

        cleaned = {}
        for name, desc in relations.items():
            norm = self.normalize(name)

            if not norm:
                continue

            if not self.is_valid(norm, desc):
                continue

            cleaned[norm] = desc

        stats = {
            "original": original,
            "cleaned": len(cleaned),
            "removed": original - len(cleaned)
        }

        return cleaned, stats