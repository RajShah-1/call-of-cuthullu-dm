from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any
import json

@dataclass
class CharacteristicValue:
    regular: str
    hard: str
    critical_extreme: str

    def get_regular(self) -> str: return self.regular
    def set_regular(self, v: str): self.regular = v

    def get_hard(self) -> str: return self.hard
    def set_hard(self, v: str): self.hard = v

    def get_critical_extreme(self) -> str: return self.critical_extreme
    def set_critical_extreme(self, v: str): self.critical_extreme = v


@dataclass
class Weapon:
    name: str
    regular: str
    hard: str
    extreme: str
    damage: str
    range: str
    attacks: str
    ammo: str
    malf: str

    def get_name(self) -> str: return self.name
    def set_name(self, v: str): self.name = v

    def get_regular(self) -> str: return self.regular
    def set_regular(self, v: str): self.regular = v

    def get_hard(self) -> str: return self.hard
    def set_hard(self, v: str): self.hard = v

    def get_extreme(self) -> str: return self.extreme
    def set_extreme(self, v: str): self.extreme = v

    def get_damage(self) -> str: return self.damage
    def set_damage(self, v: str): self.damage = v

    def get_range(self) -> str: return self.range
    def set_range(self, v: str): self.range = v

    def get_attacks(self) -> str: return self.attacks
    def set_attacks(self, v: str): self.attacks = v

    def get_ammo(self) -> str: return self.ammo
    def set_ammo(self, v: str): self.ammo = v

    def get_malf(self) -> str: return self.malf
    def set_malf(self, v: str): self.malf = v


@dataclass
class Investigator:
    id: str
    name: str
    occupation: str
    age: str
    hit_points: str
    sanity: str
    luck: str
    magic_points: str
    damage_bonus: str
    build: str
    characteristics: dict[str, CharacteristicValue]
    skills: dict[str, CharacteristicValue]
    weapons: list[Weapon]
    traits: str
    backstory: str
    roleplaying_hooks: list[str]
    gear_and_possessions: str
    ideology_beliefs: Optional[str] = None
    significant_people: Optional[str] = None
    meaningful_locations: Optional[str] = None
    treasured_possessions: Optional[str] = None

    def get_id(self) -> str: return self.id
    def set_id(self, v: str): self.id = v

    def get_name(self) -> str: return self.name
    def set_name(self, v: str): self.name = v

    def get_occupation(self) -> str: return self.occupation
    def set_occupation(self, v: str): self.occupation = v

    def get_age(self) -> str: return self.age
    def set_age(self, v: str): self.age = v

    def get_hit_points(self) -> str: return self.hit_points
    def set_hit_points(self, v: str): self.hit_points = v

    def get_sanity(self) -> str: return self.sanity
    def set_sanity(self, v: str): self.sanity = v

    def get_magic_points(self) -> str: return self.magic_points
    def set_magic_points(self, v: str): self.magic_points = v

    def get_luck(self) -> str: return self.luck
    def set_luck(self, v: str): self.luck = v

    def get_damage_bonus(self) -> str: return self.damage_bonus
    def set_damage_bonus(self, v: str): self.damage_bonus = v

    def get_build(self) -> str: return self.build
    def set_build(self, v: str): self.build = v

    def get_traits(self) -> str: return self.traits
    def set_traits(self, v: str): self.traits = v

    def get_backstory(self) -> str: return self.backstory
    def set_backstory(self, v: str): self.backstory = v

    def get_roleplaying_hooks(self) -> list[str]: return self.roleplaying_hooks
    def set_roleplaying_hooks(self, v: list[str]): self.roleplaying_hooks = v

    def get_gear_and_possessions(self) -> str: return self.gear_and_possessions
    def set_gear_and_possessions(self, v: str): self.gear_and_possessions = v

    def get_ideology_beliefs(self) -> Optional[str]: return self.ideology_beliefs
    def set_ideology_beliefs(self, v: str): self.ideology_beliefs = v

    def get_significant_people(self) -> Optional[str]: return self.significant_people
    def set_significant_people(self, v: str): self.significant_people = v

    def get_meaningful_locations(self) -> Optional[str]: return self.meaningful_locations
    def set_meaningful_locations(self, v: str): self.meaningful_locations = v

    def get_treasured_possessions(self) -> Optional[str]: return self.treasured_possessions
    def set_treasured_possessions(self, v: str): self.treasured_possessions = v

    def get_characteristic(self, key: str) -> Optional[CharacteristicValue]:
        return self.characteristics.get(key)

    def set_characteristic(self, key: str, value: CharacteristicValue):
        self.characteristics[key] = value

    def get_characteristics(self) -> dict[str, CharacteristicValue]:
        return self.characteristics

    def set_characteristics(self, v: dict[str, CharacteristicValue]):
        self.characteristics = v

    def get_skill(self, key: str) -> Optional[CharacteristicValue]:
        return self.skills.get(key)

    def set_skill(self, key: str, value: CharacteristicValue):
        self.skills[key] = value

    def get_skills(self) -> dict[str, CharacteristicValue]:
        return self.skills

    def set_skills(self, v: dict[str, CharacteristicValue]):
        self.skills = v

    def get_weapons(self) -> list[Weapon]: return self.weapons
    def set_weapons(self, v: list[Weapon]): self.weapons = v

    def get_weapon_by_name(self, name: str) -> Optional[Weapon]:
        return next((w for w in self.weapons if w.name == name), None)

    def add_weapon(self, weapon: Weapon):
        self.weapons.append(weapon)

    def remove_weapon(self, name: str):
        self.weapons = [w for w in self.weapons if w.name != name]


PLAYER_ID_TO_NAME_FILE = str(Path(__file__).resolve().parent.parent / "data" / "player_id_to_name.json")


def load_player_id_to_name(path: str | Path | None = None) -> dict[str, str]:
    """
    Load mapping from player id to DM/display name.
    Used for prompts and narration so all modules use the same names.
    """
    p = Path(path) if path else Path(PLAYER_ID_TO_NAME_FILE)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return dict(data) if isinstance(data, dict) else {}


class InvestigatorFactory:
    """
    Loads investigators from initial_character_states.json and allows
    initialization by id, name, or occupation.
    """

    DATA_FILE = str(Path(__file__).resolve().parent.parent / "data" / "initial_character_states.json")
    _cache: Optional[dict] = None  # Lazy-load cache to avoid re-reading file on every call

    @classmethod
    def _load_data(cls) -> dict:
        if cls._cache is None:
            with open(cls.DATA_FILE, "r", encoding="utf-8") as f:
                cls._cache = json.load(f)
        return cls._cache

    @classmethod
    def _parse_investigator(cls, data: dict) -> Investigator:
        characteristics = {
            k: CharacteristicValue(**v)
            for k, v in data["characteristics"].items()
        }
        skills = {
            k: CharacteristicValue(**v)
            for k, v in data["skills"].items()
        }
        weapons = [Weapon(**w) for w in data.get("weapons", [])]

        luck_val = data.get("luck") or data.get("Luck", "?")
        inv_id = data.get("id", "")
        return Investigator(
            id=inv_id,
            name=data["name"],
            occupation=data["occupation"],
            age=data["age"],
            hit_points=data["hit_points"],
            sanity=data["sanity"],
            luck=luck_val,
            magic_points=data["magic_points"],
            damage_bonus=data["damage_bonus"],
            build=data["build"],
            characteristics=characteristics,
            skills=skills,
            weapons=weapons,
            traits=data["traits"],
            backstory=data["backstory"],
            roleplaying_hooks=data["roleplaying_hooks"],
            gear_and_possessions=data["gear_and_possessions"],
            ideology_beliefs=data.get("ideology_beliefs"),
            significant_people=data.get("significant_people"),
            meaningful_locations=data.get("meaningful_locations"),
            treasured_possessions=data.get("treasured_possessions"),
        )

    @classmethod
    def get_by_occupation(cls, occupation: str) -> Investigator:
        for inv_data in cls._load_data()["investigators"]:
            if inv_data["occupation"].lower() == occupation.lower():
                return cls._parse_investigator(inv_data)
        raise ValueError(f"No investigator found with occupation: '{occupation}'")

    @classmethod
    def get_by_id(cls, player_id: str) -> Investigator:
        for inv_data in cls._load_data()["investigators"]:
            if inv_data.get("id") == player_id:
                return cls._parse_investigator(inv_data)
        raise ValueError(f"No investigator found with id: '{player_id}'")

    @classmethod
    def get_by_name(cls, name: str) -> Investigator:
        for inv_data in cls._load_data()["investigators"]:
            if inv_data["name"].lower() == name.lower():
                return cls._parse_investigator(inv_data)
        raise ValueError(f"No investigator found with name: '{name}'")

    @classmethod
    def list_occupations(cls) -> list[str]:
        return [inv["occupation"] for inv in cls._load_data()["investigators"]]

    @classmethod
    def reload(cls):
        """Force a fresh read from disk, e.g. if the file has been updated."""
        cls._cache = None

    @classmethod
    def get_all(cls) -> list[Investigator]:
        """Return all investigators from initial_character_states.json."""
        return [cls._parse_investigator(inv) for inv in cls._load_data()["investigators"]]


def investigator_to_dict(
    inv: Investigator,
    roll_information: Optional[Dict[str, Any]] = None,
    current_action: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convert an Investigator to the dict format expected by the dungeon master.

    Args:
        inv: Investigator instance
        roll_information: Optional dict with last_roll, result, value, difficulty
        current_action: Optional safety-checked action the player wants to do

    Returns:
        Dict suitable for game_data["players"] list
    """
    characteristics = {
        k: {"regular": v.regular, "hard": v.hard, "critical_extreme": v.critical_extreme}
        for k, v in inv.characteristics.items()
    }
    skills = {
        k: {"regular": v.regular, "hard": v.hard, "critical_extreme": v.critical_extreme}
        for k, v in inv.skills.items()
    }
    d = {
        "name": inv.name,
        "occupation": inv.occupation,
        "age": inv.age,
        "hit_points": inv.hit_points,
        "sanity": inv.sanity,
        "luck": inv.luck,
        "characteristics": characteristics,
        "skills": skills,
        "backstory": inv.backstory or "",
        "traits": inv.traits or "",
    }
    if roll_information:
        d["roll_information"] = roll_information
    if current_action is not None:
        d["current_action"] = current_action
    return d


# --- Example usage ---
if __name__ == "__main__":
    agent = InvestigatorFactory.get_by_occupation("Bureau Agent")
    print(f"Loaded: {agent.get_occupation()}, Age: {agent.get_age()}")
    print(f"STR: {agent.get_characteristic('STR').get_regular()}")
    print(f"Fighting skill: {agent.get_skill('Fighting (Brawl)').get_regular()}")

    agent.set_hit_points("10")
    print(f"Updated HP: {agent.get_hit_points()}")

    print(f"\nAvailable investigators: {InvestigatorFactory.list_occupations()}")
