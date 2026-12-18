 
import json
from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt


def format_options(options):
    """Return a slash-separated string of valid option values for prompts."""
    return "/".join(options)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class InvalidInputError(ValueError):
    pass


class DuplicatePetError(InvalidInputError):
    pass



# ---------------------------------------------------------------------------
# Regular-expression validation
# ---------------------------------------------------------------------------

class PetValidator:
    
    DIGITS = "0123456789"
    PET_ID_PREFIX = "PET-"     
    PET_ID_DIGITS = 4
    WEIGHT_UNIT = " kg"         
    MIN_AGE = 0
    MAX_AGE = 22

    @staticmethod
    def _is_digits(text):
        return len(text) > 0 and all(ch in PetValidator.DIGITS for ch in text)

    @staticmethod
    def _has_number_format(text, decimal_required):
        if not isinstance(text, str):
            return False
        whole, dot, fraction = text.partition(".")
        if not PetValidator._is_digits(whole):
            return False
        if not dot:
            return not decimal_required
        return len(fraction) == 1 and fraction in PetValidator.DIGITS

    @staticmethod
    def validate_pet_id(text):
        prefix = PetValidator.PET_ID_PREFIX
        valid = (isinstance(text, str)
                 and len(text) == len(prefix) + PetValidator.PET_ID_DIGITS
                 and text.startswith(prefix)
                 and PetValidator._is_digits(text[len(prefix):]))
        if not valid:
            raise InvalidInputError(
                f"Invalid Pet ID {text!r}. Use 'PET-' followed by exactly four "
                f"digits, e.g. PET-1025 (case-sensitive).")
        return text

    @staticmethod
    def validate_age_value(age):
        try:
            value = float(age)
        except (TypeError, ValueError):
            raise InvalidInputError(f"Age {age!r} is not a number.")
        if not (PetValidator.MIN_AGE <= value <= PetValidator.MAX_AGE):
            raise InvalidInputError(
                f"Age must be between {PetValidator.MIN_AGE} and "
                f"{PetValidator.MAX_AGE} years inclusive.")
        return value

    @staticmethod
    def validate_age(text):
        if not PetValidator._has_number_format(text, decimal_required=False):
            raise InvalidInputError(
                f"Invalid age {text!r}. Use a whole number or one decimal place, "
                f"e.g. 5 or 5.5.")
        return PetValidator.validate_age_value(float(text))

    @staticmethod
    def validate_weight_value(weight):
        try:
            value = float(weight)
        except (TypeError, ValueError):
            raise InvalidInputError(f"Weight {weight!r} is not a number.")
        if not np.isfinite(value) or value <= 0:
            raise InvalidInputError("Weight must be a number greater than 0.")
        return value

    @staticmethod
    def validate_weight(text):
        unit = PetValidator.WEIGHT_UNIT
        valid = (isinstance(text, str) and text.endswith(unit)
                 and PetValidator._has_number_format(text[:-len(unit)],
                                                     decimal_required=True))
        if not valid:
            raise InvalidInputError(
                f"Invalid weight {text!r}. Use digits, one decimal place, a space "
                f"and 'kg', e.g. 21.3 kg (case-sensitive).")
        return PetValidator.validate_weight_value(float(text[:-len(unit)]))

    @staticmethod
    def validate_free_text(text, label):
        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError(f"{label} cannot be blank.")
        if any(ch in text for ch in ",\r\n"):
            raise InvalidInputError(
                f"{label} cannot contain commas or line breaks "
                f"(Pet.txt is comma-separated).")
        return text.strip()

    @staticmethod
    def validate_name(text):
        return PetValidator.validate_free_text(text, "Name")

    @staticmethod
    def validate_colour(text):
        return PetValidator.validate_free_text(text, "Colour")


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class PetBreed(ABC):
    VALID_SIZES = ("Mini", "Small", "Medium", "Large", "Giant")
    VALID_COATS = ("Short", "Medium", "Long", "Other")
    VALID_ENERGY = ("Low", "Medium", "High")
    VALID_SHEDDING = ("None", "Minimal", "Some", "Medium", "Heavy")

    BREED_NAME = "Unknown"
    PET_TYPE = "Unknown"         
    SIZE = "Medium"
    COAT = "Short"
    ENERGY_LEVEL = "Medium"
    SHEDDING = "Some"
    TYPICAL_WEIGHT_KG = (0.0, 0.0)   
    COMMON_COLOURS = ()

    def __init__(self, pet_id, name, age, colour, weight):

        self.pet_id = pet_id
        self.name = name
        self.age = age
        self.colour = colour
        self.weight = weight

    # -- Individual attributes

    @property
    def pet_id(self):
        return self._pet_id

    @pet_id.setter
    def pet_id(self, value):
        self._pet_id = PetValidator.validate_pet_id(value)

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = PetValidator.validate_name(value)

    @property
    def age(self):
        return self._age

    @age.setter
    def age(self, value):
        self._age = PetValidator.validate_age_value(value)

    @property
    def colour(self):
        return self._colour

    @colour.setter
    def colour(self, value):
        self._colour = PetValidator.validate_colour(value)

    @property
    def weight(self):
        return self._weight

    @weight.setter
    def weight(self, value):
        self._weight = PetValidator.validate_weight_value(value)

    @property
    def class_name(self):
        return type(self).__name__

    # -- Breed-level helpers

    @classmethod
    def get_breed_name(cls):
        return cls.BREED_NAME

    @classmethod
    def get_pet_type(cls):
        return cls.PET_TYPE

    @classmethod
    def typical_weight_text(cls):
        low, high = cls.TYPICAL_WEIGHT_KG
        return f"{low:g}-{high:g} kg"

    @classmethod
    def matches(cls, pet_type=None, size=None, coat=None,
                energy_level=None, shedding=None):
        checks = ((pet_type, cls.PET_TYPE), (size, cls.SIZE), (coat, cls.COAT),
                  (energy_level, cls.ENERGY_LEVEL), (shedding, cls.SHEDDING))
        for wanted, actual in checks:
            if wanted and actual.casefold() != wanted.casefold():
                return False
        return True

    @classmethod
    @abstractmethod
    def breed_info(cls):

        low, high = cls.TYPICAL_WEIGHT_KG
        return (
            f"Breed name: {cls.BREED_NAME}\n"
            f"Pet type: {cls.PET_TYPE}\n"
            f"Size: {cls.SIZE}\n"
            f"Coat: {cls.COAT}\n"
            f"Energy level: {cls.ENERGY_LEVEL}\n"
            f"Shedding: {cls.SHEDDING}\n"
            f"Typical weight: {cls.typical_weight_text()}\n"
            f"Common colours: {', '.join(cls.COMMON_COLOURS)}"
        )

    # -- Individual-pet behaviour

    def weight_in_typical_range(self):
   
        low, high = self.TYPICAL_WEIGHT_KG
        return low <= self._weight <= high

    def update_details(self, name, age, colour, weight):
        """Update the individual attributes (each value is validated)."""
        self.name = name
        self.age = age
        self.colour = colour
        self.weight = weight

    def display_info(self):
        """Return this individual pet's details followed by its typical breed values."""
        if self.weight_in_typical_range():
            note = "within the typical breed range"
        else:
            note = "outside the typical breed range, still valid"
        return (
            f"Pet ID: {self._pet_id}\n"
            f"Name: {self._name}\n"
            f"Class: {self.class_name}\n"
            f"Age: {self._age:g} years\n"
            f"Colour: {self._colour}\n"
            f"Actual weight: {self._weight:.1f} kg ({note})\n"
            f"--- Typical breed values ---\n"
            f"{self.breed_info()}"
        )

    # -- Serialization -----------------------------------------------------

    def to_dict(self):

        return {
            "class_name": self.class_name,
            "pet_id": self._pet_id,
            "name": self._name,
            "age": self._age,
            "colour": self._colour,
            "weight": self._weight,
        }

    def to_record(self):
        
        return [self.class_name, self._pet_id, self._name,
                f"{self._age:g}", self._colour, f"{self._weight:.1f}"]

    @staticmethod
    def from_dict(data):
        breed_class = get_breed_class(data["class_name"])
        return breed_class(pet_id=data["pet_id"], name=data["name"],
                           age=data["age"], colour=data["colour"],
                           weight=data["weight"])

    @staticmethod
    def from_record(fields):
        if len(fields) != 6:
            raise ValueError(f"Expected 6 fields but found {len(fields)}.")
        class_name, pet_id, name, age, colour, weight = (f.strip() for f in fields)
        breed_class = get_breed_class(class_name)
        return breed_class(pet_id=pet_id, name=name, age=float(age),
                           colour=colour, weight=float(weight))

    def __str__(self):
        """Return the pet details via display_info()."""
        return self.display_info()

    def __repr__(self):
        return f"{self.class_name}({self._pet_id!r}, {self._name!r})"


# ---------------------------------------------------------------------------
# Type classes
# ---------------------------------------------------------------------------

class DogBreed(PetBreed):
    """Information common to dog breeds."""

    PET_TYPE = "Dog"
    HEIGHT = "Unknown"
    ACTIVITIES = "Unknown"
    TEMPERAMENT = "Unknown"

    @classmethod
    def breed_info(cls):
        return (
            f"{super().breed_info()}\n"
            f"Height: {cls.HEIGHT}\n"
            f"Activities: {cls.ACTIVITIES}\n"
            f"Temperament: {cls.TEMPERAMENT}"
        )


class CatBreed(PetBreed):
    """Information common to cat breeds."""

    PET_TYPE = "Cat"
    TEMPERAMENT = "Unknown"

    @classmethod
    def breed_info(cls):
        return (
            f"{super().breed_info()}\n"
            f"Temperament: {cls.TEMPERAMENT}"
        )


# ---------------------------------------------------------------------------
# Concrete breed classes (typical/default values live here)
# ---------------------------------------------------------------------------

class Chihuahua(DogBreed):
    """Chihuahu typical values   each object is one individual Chihuahua."""

    BREED_NAME = "Chihuahua"
    SIZE = "Mini"
    COAT = "Short"
    ENERGY_LEVEL = "Medium"
    SHEDDING = "Minimal"
    TYPICAL_WEIGHT_KG = (1.8, 2.7)
    COMMON_COLOURS = ("Fawn", "Black", "Cream", "Chocolate", "White")
    HEIGHT = "20 cm"
    ACTIVITIES = "Conformation, obedience, rally obedience"
    TEMPERAMENT = ("Bold and confident; despite their small size they often "
                   "have a larger-than-life personality")
    LIFESPAN = "15 years"
    GROOMING = "Minimal - occasional brushing"

    @classmethod
    def breed_info(cls):
        return (f"{super().breed_info()}\n"
                f"Lifespan: {cls.LIFESPAN}\n"
                f"Grooming: {cls.GROOMING}")


class Boxer(DogBreed):
    """Boxer typical values each object is one individual Boxer."""

    BREED_NAME = "Boxer"
    SIZE = "Medium"
    COAT = "Short"
    ENERGY_LEVEL = "High"
    SHEDDING = "Medium"
    TYPICAL_WEIGHT_KG = (27.0, 36.0)
    COMMON_COLOURS = ("Fawn", "Brindle", "White")
    HEIGHT = "58 cm"
    ACTIVITIES = "Agility, obedience, conformation, rally"
    TEMPERAMENT = "Energetic, affectionate, playful and loyal"
    LIFESPAN = "11 years"
    GROOMING = "Minimal - weekly brushing"

    @classmethod
    def breed_info(cls):
        return (f"{super().breed_info()}\n"
                f"Lifespan: {cls.LIFESPAN}\n"
                f"Grooming: {cls.GROOMING}")


class BorderCollie(DogBreed):
    """Border Collie typical values; each object is one individual Border Collie."""

    BREED_NAME = "Border Collie"
    SIZE = "Medium"
    COAT = "Medium"
    ENERGY_LEVEL = "High"
    SHEDDING = "Medium"
    TYPICAL_WEIGHT_KG = (14.0, 20.0)
    COMMON_COLOURS = ("Black/White", "Red/White", "Blue Merle")
    HEIGHT = "46-56 cm"
    ACTIVITIES = "Herding, agility, obedience, flyball"
    TEMPERAMENT = "Intelligent, energetic, responsive and hard-working"
    LIFESPAN = "12-15 years"
    GROOMING = "Regular brushing - two to three times weekly"

    @classmethod
    def breed_info(cls):
        return (f"{super().breed_info()}\n"
                f"Lifespan: {cls.LIFESPAN}\n"
                f"Grooming: {cls.GROOMING}")


class Manx(CatBreed):
    """Manx typical values each object is one individual Manx."""

    BREED_NAME = "Manx"
    SIZE = "Medium"
    COAT = "Short"
    ENERGY_LEVEL = "High"
    SHEDDING = "Some"
    TYPICAL_WEIGHT_KG = (4.0, 7.0)
    COMMON_COLOURS = ("Black", "White", "Cream", "Tabby", "Calico")
    TEMPERAMENT = "Playful, loyal, intelligent and sociable"
    LIFESPAN = "10-15 years"
    GROOMING = "Weekly brushing"

    @classmethod
    def breed_info(cls):
        return (f"{super().breed_info()}\n"
                f"Lifespan: {cls.LIFESPAN}\n"
                f"Grooming: {cls.GROOMING}")


class MaineCoon(CatBreed):
    """Maine Coon typical values each object is one individual Maine Coon."""

    BREED_NAME = "Maine Coon"
    SIZE = "Large"
    COAT = "Medium"
    ENERGY_LEVEL = "Medium"
    SHEDDING = "Medium"
    TYPICAL_WEIGHT_KG = (4.0, 8.0)
    COMMON_COLOURS = ("Brown", "Black", "White")
    TEMPERAMENT = "Gentle, friendly, intelligent and sociable"
    LIFESPAN = "12-15 years"
    GROOMING = "Twice-weekly brushing"

    @classmethod
    def breed_info(cls):
        return (f"{super().breed_info()}\n"
                f"Lifespan: {cls.LIFESPAN}\n"
                f"Grooming: {cls.GROOMING}")


class Bengal(CatBreed):


    BREED_NAME = "Bengal"
    SIZE = "Medium"
    COAT = "Short"
    ENERGY_LEVEL = "High"
    SHEDDING = "Minimal"
    TYPICAL_WEIGHT_KG = (3.5, 7.0)
    COMMON_COLOURS = ("Brown Spotted", "Silver", "Snow")
    TEMPERAMENT = "Active, curious, playful and intelligent"
    LIFESPAN = "12-16 years"
    GROOMING = "Minimal - weekly brushing"

    @classmethod
    def breed_info(cls):
        return (f"{super().breed_info()}\n"
                f"Lifespan: {cls.LIFESPAN}\n"
                f"Grooming: {cls.GROOMING}")


# Maps the class name stored in Pet.txt / Pet.pkl to the concrete class.
BREED_CLASSES = {cls.__name__: cls for cls in
                 (Chihuahua, Boxer, BorderCollie, Manx, MaineCoon, Bengal)}


def get_breed_class(class_name):
    try:
        return BREED_CLASSES[class_name]
    except KeyError:
        raise ValueError(f"Unknown breed class '{class_name}'") from None


# ---------------------------------------------------------------------------
# Design pattern: Singleton
# ---------------------------------------------------------------------------

class PetRegistry:


    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super().__new__(cls)
            instance._pets = []
            cls._instance = instance
        return cls._instance

    @classmethod
    def reset_instance(cls):
  
        cls._instance = None

    def add_pet(self, pet):
    
        if self.is_id_taken(pet.pet_id):
            raise DuplicatePetError(f"Pet ID {pet.pet_id} already exists.")
        self._pets.append(pet)

    def is_id_taken(self, pet_id, ignore=None):
  
        return any(p.pet_id == pet_id and p is not ignore for p in self._pets)

    def find_by_id(self, pet_id):
    
        wanted = pet_id.strip().casefold()
        for pet in self._pets:
            if pet.pet_id.casefold() == wanted:
                return pet
        return None

    def find_by_name(self, name):
       
        wanted = name.strip().casefold()
        return [p for p in self._pets if wanted and wanted in p.name.casefold()]

    def search(self, query):
        """Search by Pet ID"""
        results = []
        by_id = self.find_by_id(query)
        if by_id is not None:
            results.append(by_id)
        for pet in self.find_by_name(query):
            if pet not in results:
                results.append(pet)
        return results

    def delete_pet(self, pet_id):
        """Delete the pet with this Pet ID """
        pet = self.find_by_id(pet_id)
        if pet is None:
            return False
        self._pets.remove(pet)
        return True

    def all_pets(self):
        """Return a copy of the list of all pets """
        return list(self._pets)

    def clear(self):
        self._pets.clear()

    def __len__(self):
        return len(self._pets)


# ---------------------------------------------------------------------------
# File I/O (Pet.txt and Pet.pkl)
# ---------------------------------------------------------------------------


import json


class PetStorage:

    TEXT_FILE = "Pet.txt"
    JSON_FILE = "Pet.json"

    def __init__(self, text_file=None, json_file=None):
        self.text_file = text_file or self.TEXT_FILE
        self.json_file = json_file or self.JSON_FILE

    # -- Loading --

    def load(self, registry):
        try:
            count = self.load_from_json(registry)
            print(f"Loaded {count} pet(s) from '{self.json_file}'.")
            return count

        except FileNotFoundError:
            pass  # No JSON file: use the text file

        except (OSError, ValueError, TypeError, AttributeError,
                ImportError, IndexError) as error:
            print(
                f"Could not use '{self.json_file}' ({error}). "
                f"Falling back to '{self.text_file}'."
            )
            registry.clear()

        try:
            count = self.load_from_text(registry)

        except FileNotFoundError:
            print(
                f"No '{self.json_file}' or '{self.text_file}' found. "
                "Starting with an empty collection."
            )
            return 0

        except OSError as error:
            print(f"Could not read '{self.text_file}': {error}")
            return 0

        print(f"Loaded {count} pet(s) from '{self.text_file}'.")
        return count

    def load_from_text(self, registry):
        loaded = 0

        with open(self.text_file, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    pet = PetBreed.from_record(line.strip().split(","))
                    registry.add_pet(pet)
                    loaded += 1

                except (KeyError, TypeError, ValueError) as error:
                    print(
                        f"Skipping malformed record on line "
                        f"{line_number}: {error}"
                    )

        return loaded

    def load_from_json(self, registry):
        with open(self.json_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            raise ValueError(
                "The JSON file must contain a list of pet records"
            )

        loaded = 0

        for index, item in enumerate(data, start=1):
            try:
                pet = PetBreed.from_dict(item)
                registry.add_pet(pet)
                loaded += 1

            except (KeyError, TypeError, ValueError) as error:
                print(
                    f"Skipping malformed stored object {index}: {error}"
                )

        return loaded

    # -- Saving --

    def save_text(self, registry):
        with open(self.text_file, "w", encoding="utf-8") as file:
            for pet in registry.all_pets():
                file.write(",".join(pet.to_record()) + "\n")

    def save_to_json(self, registry):
        with open(self.json_file, "w", encoding="utf-8") as file:
            json.dump(
                [pet.to_dict() for pet in registry.all_pets()],
                file,
                indent=4
            )

    def save_all(self, registry):
        """Save to both files. Returns True on success."""
        try:
            self.save_text(registry)
            self.save_to_json(registry)

        except OSError as error:
            print(f"Could not save pet data: {error}")
            return False

        print(
            f"Pet data saved to '{self.text_file}' "
            f"and '{self.json_file}'."
        )
        return True


# ---------------------------------------------------------------------------
# Analysis (prepares the data used for the figures and the text report)
# ---------------------------------------------------------------------------

class PetAnalyzer:

    def __init__(self, pets):
        self._pets = list(pets)

    def total_pets(self):
        return len(self._pets)

    def count_by_type(self):
     
        counts = {}
        for pet in self._pets:
            counts[pet.get_pet_type()] = counts.get(pet.get_pet_type(), 0) + 1
        return dict(sorted(counts.items()))

    def count_by_breed(self):
   
        counts = {}
        for pet in self._pets:
            counts[pet.get_breed_name()] = counts.get(pet.get_breed_name(), 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    def weights(self):
     
        return [pet.weight for pet in self._pets]

    def average_weight(self):
        weights = self.weights()
        return float(np.mean(weights)) if weights else 0.0

    def average_age(self):
        ages = [pet.age for pet in self._pets]
        return float(np.mean(ages)) if ages else 0.0

    def _average_by(self, key_function):
        groups = {}
        for pet in self._pets:
            groups.setdefault(key_function(pet), []).append(pet.weight)
        return {key: float(np.mean(values))
                for key, values in sorted(groups.items())}

    def average_weight_by_type(self):
        return self._average_by(lambda pet: pet.get_pet_type())

    def average_weight_by_breed(self):
        return self._average_by(lambda pet: pet.get_breed_name())

    def pets_outside_typical_weight(self):
    
        return [pet for pet in self._pets if not pet.weight_in_typical_range()]

    def build_report(self, figure_files=None):
      
        lines = ["===== PetMatch Individual-Pet Analysis Report =====",
                 f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", ""]

        total = self.total_pets()
        if total == 0:
            lines.append("No individual pets are currently loaded.")
        else:
            lines.append(f"Total number of pets: {total}")
            lines.append(f"Average age: {self.average_age():.1f} years")
            lines.append(f"Average weight (all pets): {self.average_weight():.1f} kg")
            weights = self.weights()
            lines.append(f"Lightest / heaviest pet: {min(weights):.1f} kg / "
                         f"{max(weights):.1f} kg")

            lines += ["", "Pets by type:"]
            for pet_type, count in self.count_by_type().items():
                average = self.average_weight_by_type()[pet_type]
                lines.append(f"  {pet_type}: {count} "
                             f"({count / total:.0%}), average weight {average:.1f} kg")

            lines += ["", "Pets by breed:"]
            averages = self.average_weight_by_breed()
            for breed, count in self.count_by_breed().items():
                lines.append(f"  {breed}: {count}, average weight "
                             f"{averages[breed]:.1f} kg")

            lines += ["", "Pets outside their breed's typical weight range "
                          "(still valid):"]
            outside = self.pets_outside_typical_weight()
            if outside:
                for pet in outside:
                    lines.append(f"  {pet.pet_id} {pet.name} ({pet.get_breed_name()}): "
                                 f"{pet.weight:.1f} kg, typical "
                                 f"{pet.typical_weight_text()}")
            else:
                lines.append("  None")

        lines += ["", "Generated figures:"]
        if figure_files:
            lines += [f"  {name}" for name in figure_files]
        else:
            lines.append("  None generated yet")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Matplotlib visualisation
# ---------------------------------------------------------------------------

class PetVisualizer:
  

    BAR_FILE = "PetAnalysis_breed_bar.png"
    PIE_FILE = "PetAnalysis_type_pie.png"
    HIST_FILE = "PetAnalysis_weight_hist.png"

    def __init__(self, output_dir=".", show=True):
        self.output_dir = output_dir
        self.show = show
        self.generated_files = []   # file names created so far

    def _finish(self, fig, filename, show):
   
        path = f"{self.output_dir}/{filename}"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        if self.show if show is None else show:
            plt.show()
        plt.close(fig)
        if filename not in self.generated_files:
            self.generated_files.append(filename)
        return path

    @staticmethod
    def _integer_yticks(ax, top):
     
        step = max(1, int(np.ceil(top / 10)))
        ax.set_yticks(np.arange(0, top + step, step))

    @staticmethod
    def _require_pets(analyzer):
        if analyzer.total_pets() == 0:
            raise ValueError("There are no pets to visualise.")

    def bar_breed_counts(self, analyzer, show=None):
      
        self._require_pets(analyzer)
        counts = analyzer.count_by_breed()
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(list(counts), list(counts.values()), color="#1f77b4")
        ax.bar_label(bars)
        ax.set_title("Individual Pets by Breed")
        ax.set_xlabel("Breed")
        ax.set_ylabel("Number of individual pets")
        self._integer_yticks(ax, max(counts.values()))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        return self._finish(fig, self.BAR_FILE, show)

    def pie_type_distribution(self, analyzer, show=None):
      
        self._require_pets(analyzer)
        counts = analyzer.count_by_type()
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(list(counts.values()), labels=list(counts), autopct="%1.0f%%",
               colors=["#1f77b4", "#ff7f0e"][:len(counts)])
        ax.set_title("Pet Type Distribution")
        return self._finish(fig, self.PIE_FILE, show)

    def histogram_weights(self, analyzer, show=None):
     
        self._require_pets(analyzer)
        fig, ax = plt.subplots(figsize=(8, 5))
        bin_counts, _, _ = ax.hist(analyzer.weights(), bins=10, color="#1f77b4",
                                   edgecolor="black")
        ax.set_title("Individual Pet Weight Distribution")
        ax.set_xlabel("Actual weight (kg)")
        ax.set_ylabel("Number of pets")
        self._integer_yticks(ax, int(max(bin_counts)))
        return self._finish(fig, self.HIST_FILE, show)

    def generate_all(self, analyzer, show=None):
       
        return [self.bar_breed_counts(analyzer, show),
                self.pie_type_distribution(analyzer, show),
                self.histogram_weights(analyzer, show)]


# ---------------------------------------------------------------------------
# PetMatch - breed recommendation, reports and the program menu
# ---------------------------------------------------------------------------

class PetMatch:
  

    REPORT_FILE = "PetMatch_report.txt"
    ANALYSIS_FILE = "PetAnalysis_report.txt"

    def __init__(self, registry=None, storage=None, visualizer=None,
                 report_file=None, analysis_file=None, auto_load=True):
        self._registry = registry if registry is not None else PetRegistry()
        self._storage = storage if storage is not None else PetStorage()
        self._visualizer = visualizer if visualizer is not None else PetVisualizer()
        self.report_file = report_file or self.REPORT_FILE
        self.analysis_file = analysis_file or self.ANALYSIS_FILE
        if auto_load:
            self._storage.load(self._registry)

    # -- PetMatch breed recommendation (retained from Assignment 2) ---------

    def find_matching_breeds(self, criteria):
      
        return [breed_class for breed_class in BREED_CLASSES.values()
                if breed_class.matches(**criteria)]

    def generate_report(self, criteria):
  
        matched = self.find_matching_breeds(criteria)
        shown = ", ".join(f"{key.replace('_', ' ')}={value}"
                          for key, value in criteria.items())
        lines = ["===== PetMatch Summary Report =====", f"Criteria: {shown}", ""]

        if not matched:
            lines.append("No breed matched the selected criteria.")
        else:
            for breed_class in matched:
                lines.append(breed_class.breed_info())
                lines.append("-" * 30)

        report_text = "\n".join(lines)
        print("\n" + report_text)
        self._write_text_file(self.report_file, report_text, "Report")
        return matched

    # -- Analysis

    def _analyzer(self):
        return PetAnalyzer(self._registry.all_pets())

    def generate_analysis_report(self, figure_files=None):
    
        report_text = self._analyzer().build_report(
            self._visualizer.generated_files if figure_files is None
            else figure_files)
        self._write_text_file(self.analysis_file, report_text, "Analysis report")
        return report_text

    def _write_text_file(self, filename, text, label):
        try:
            with open(filename, "w", encoding="utf-8") as file:
                file.write(text)
            print(f"\n{label} saved to '{filename}'.")
            return True
        except OSError as error:
            print(f"Could not save the {label.lower()}: {error}")
            return False

    # -- Input helpers (exception handling) 

    def _read_required(self, prompt):
       
        while True:
            value = input(prompt).strip()
            try:
                if not value:
                    raise InvalidInputError("This value cannot be blank.")
                return value
            except InvalidInputError as error:
                print(error)

    def _read_choice(self, prompt, valid_options):
       
        while True:
            value = input(prompt).strip()
            try:
                for option in valid_options:
                    if value.casefold() == option.casefold():
                        return option
                raise InvalidInputError(
                    f"Invalid entry '{value}'. Valid options: "
                    f"{format_options(valid_options)}")
            except InvalidInputError as error:
                print(error)

    def _read_validated(self, prompt, validator, allow_blank=False):
       
        while True:
            value = input(prompt).strip()
            if allow_blank and not value:
                return None
            try:
                return validator(value)
            except InvalidInputError as error:
                print(error)

    def _unique_pet_id(self, text, ignore=None):
     
        pet_id = PetValidator.validate_pet_id(text)
        if self._registry.is_id_taken(pet_id, ignore=ignore):
            raise DuplicatePetError(f"Pet ID {pet_id} is already in use.")
        return pet_id

    def _choose_breed_class(self):
   
        classes = list(BREED_CLASSES.values())
        print("\nAvailable breeds:")
        for number, breed_class in enumerate(classes, start=1):
            print(f"  {number}. {breed_class.BREED_NAME} ({breed_class.PET_TYPE})")

        while True:
            value = input("Choose a breed by number or name: ").strip()
            try:
                if value.isdigit():
                    index = int(value)
                    if 1 <= index <= len(classes):
                        return classes[index - 1]
                else:
                    for breed_class in classes:
                        if value.casefold() in (breed_class.BREED_NAME.casefold(),
                                                breed_class.__name__.casefold()):
                            return breed_class
                raise InvalidInputError(f"'{value}' is not an available breed.")
            except InvalidInputError as error:
                print(error)

    # -- Menu actions ------------------------------------------------------

    def _display_all_pets(self):
    
        pets = self._registry.all_pets()
        if not pets:
            print("No pets are stored.")
            return
        print(f"\n===== ALL PETS ({len(pets)}) =====")
        for pet in pets:
            print(pet.display_info())
            print("-" * 30)

    def _search_pets_menu(self):
     
        query = self._read_required("Enter a Pet ID or pet name to search: ")
        results = self._registry.search(query)
        if not results:
            print("No pet found.")
            return
        print(f"\n{len(results)} pet(s) found:")
        for pet in results:
            print(pet.display_info())
            print("-" * 30)

    def _create_pet_menu(self):
     
        breed_class = self._choose_breed_class()
        print(f"\nCreating a new {breed_class.BREED_NAME}. Typical weight is "
              f"{breed_class.typical_weight_text()}; common colours: "
              f"{', '.join(breed_class.COMMON_COLOURS)} (these are only guides).")

        pet_id = self._read_validated("Pet ID (PET-1234): ", self._unique_pet_id)
        name = self._read_validated("Name: ", PetValidator.validate_name)
        age = self._read_validated("Age in years (0-22, e.g. 5 or 5.5): ",
                                   PetValidator.validate_age)
        colour = self._read_validated("Colour: ", PetValidator.validate_colour)
        weight = self._read_validated("Weight (e.g. 21.3 kg): ",
                                      PetValidator.validate_weight)

        pet = breed_class(pet_id, name, age, colour, weight)
        self._registry.add_pet(pet)
        print("\nPet created successfully.")
        print(pet)

    def _modify_pet_menu(self):
       
        pet = self._registry.find_by_id(self._read_required("Enter the Pet ID to modify: "))
        if pet is None:
            print("No pet found.")
            return

        print("\nCurrent pet:")
        print(pet)
        print("\nEnter new values (leave blank to keep the current value).")

        new_id = self._read_validated(
            "New Pet ID: ", lambda text: self._unique_pet_id(text, ignore=pet),
            allow_blank=True)
        name = self._read_validated("New name: ", PetValidator.validate_name,
                                    allow_blank=True)
        age = self._read_validated("New age (0-22): ", PetValidator.validate_age,
                                   allow_blank=True)
        colour = self._read_validated("New colour: ", PetValidator.validate_colour,
                                      allow_blank=True)
        weight = self._read_validated("New weight (e.g. 21.3 kg): ",
                                      PetValidator.validate_weight, allow_blank=True)

        if new_id is not None:
            pet.pet_id = new_id
        pet.update_details(
            name if name is not None else pet.name,
            age if age is not None else pet.age,
            colour if colour is not None else pet.colour,
            weight if weight is not None else pet.weight)

        print("\nPet updated successfully.")
        print(pet)

    def _delete_pet_menu(self):
       
        pet = self._registry.find_by_id(self._read_required("Enter the Pet ID to delete: "))
        if pet is None:
            print("No pet found.")
            return

        print("\nPet found:")
        print(pet)
        confirmation = input("\nConfirm deletion (Y/N): ").strip().casefold()
        if confirmation in ("y", "yes"):
            self._registry.delete_pet(pet.pet_id)
            print("Pet deleted successfully.")
        else:
            print("Deletion cancelled.")

    def _generate_report_menu(self):
  
        print("\n===== Generate PetMatch Report =====")
        pet_type = self._read_choice("Pet type (Dog/Cat): ", ("Dog", "Cat"))

        optional_fields = [
            ("size", PetBreed.VALID_SIZES),
            ("coat", PetBreed.VALID_COATS),
            ("energy_level", PetBreed.VALID_ENERGY),
            ("shedding", PetBreed.VALID_SHEDDING),
        ]

        print("Select at least two additional preferences from Size, Coat, "
              "Energy and Shedding.")
        print("Leave a field blank to treat it as 'Any'.")

        while True:
            criteria = {"pet_type": pet_type}
            selected_count = 0

            for field_name, valid_values in optional_fields:
                label = field_name.replace("_", " ").title()
                value = input(
                    f"{label} ({format_options(valid_values)}) or blank: ").strip()
                if not value:
                    continue

                matched_value = next((option for option in valid_values
                                      if value.casefold() == option.casefold()), None)
                if matched_value is None:
                    print(f"'{value}' is not a valid {label.lower()}. Skipping this field.")
                    continue

                criteria[field_name] = matched_value
                selected_count += 1

            if selected_count >= 2:
                break
            print(f"\nOnly {selected_count} valid additional preference(s) selected. "
                  f"Please try again.\n")

        self.generate_report(criteria)

    def _analysis_menu(self):
     
        print()
        print(self._analyzer().build_report(self._visualizer.generated_files))

    def _figures_menu(self):
        """Display and save one or all of the Matplotlib figures."""
        analyzer = self._analyzer()
        if analyzer.total_pets() == 0:
            print("No pets are loaded, so there is nothing to visualise.")
            return

        print("\n===== Figures =====")
        print("1. Bar chart - pets by breed")
        print("2. Pie chart - dogs vs cats")
        print("3. Histogram - actual weights")
        print("4. All three")
        choice = input("Enter your choice: ").strip()

        actions = {
            "1": self._visualizer.bar_breed_counts,
            "2": self._visualizer.pie_type_distribution,
            "3": self._visualizer.histogram_weights,
            "4": self._visualizer.generate_all,
        }
        if choice not in actions:
            print("Invalid choice.")
            return

        result = actions[choice](analyzer)
        paths = result if isinstance(result, list) else [result]
        for path in paths:
            print(f"Figure saved to '{path}'.")

    def _export_analysis_menu(self):
       
        analyzer = self._analyzer()
        if analyzer.total_pets() > 0 and not self._visualizer.generated_files:
            # Produce the figures quietly so the report can list their filenames.
            self._visualizer.generate_all(analyzer, show=False)
        self.generate_analysis_report()

    def menu(self):
 
        actions = {
            "1": self._display_all_pets,
            "2": self._search_pets_menu,
            "3": self._create_pet_menu,
            "4": self._modify_pet_menu,
            "5": self._delete_pet_menu,
            "6": self._generate_report_menu,
            "7": self._analysis_menu,
            "8": self._figures_menu,
            "9": self._export_analysis_menu,
        }
        while True:
            print("\n===== PetMatch =====")
            print("1. View all pets")
            print("2. Search for a pet (Pet ID or name)")
            print("3. Create a pet")
            print("4. Modify a pet")
            print("5. Delete a pet")
            print("6. Generate PetMatch breed recommendation")
            print("7. Individual-pet analysis")
            print("8. Display and export figures")
            print("9. Export analysis report")
            print("X. Exit")

            try:
                choice = input("Enter your choice: ").strip().casefold()
                if choice in ("x", "exit"):
                    break
                action = actions.get(choice)
                if action is None:
                    print("Invalid choice. Please try again.")
                else:
                    action()
            except (EOFError, KeyboardInterrupt):
                print("\nInput closed - exiting.")
                break

        self._storage.save_all(self._registry)
        print("Thank you for using PetMatch.")


def main():
    PetMatch().menu()


if __name__ == "__main__":  # pragma: no cover
    main()