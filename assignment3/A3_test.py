

import json
import unittest

import matplotlib
matplotlib.use("Agg")   # no pop-up windows while testing

import A3
from A3 import (BREED_CLASSES, Bengal, BorderCollie, Boxer, CatBreed,
                Chihuahua, DogBreed, DuplicatePetError, InvalidInputError,
                MaineCoon, Manx, PetAnalyzer, PetBreed, PetMatch, PetRegistry,
                PetStorage, PetValidator, PetVisualizer)


class Capture:

    def __init__(self):
        self.parts = []

    def __call__(self, *objects, sep=" ", end="\n", **kwargs):
        self.parts.append(sep.join(str(item) for item in objects) + end)

    def __enter__(self):
        A3.print = self
        return self

    def __exit__(self, *error_info):
        del A3.print
        return False

    def getvalue(self):
        return "".join(self.parts)


class FakeInput:


    def __init__(self, answers):
        self.answers = list(answers)

    def __call__(self, prompt=""):
        if not self.answers:
            raise AssertionError("input() was called more times than expected")
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def __enter__(self):
        A3.input = self
        return self

    def __exit__(self, *error_info):
        del A3.input
        return False


class Stub:


    def __init__(self, error=None):
        self.call_count = 0
        self.error = error

    def __call__(self, *args, **kwargs):
        self.call_count += 1
        if self.error is not None:
            raise self.error


class Replace:


    def __init__(self, obj, name, replacement):
        self.obj, self.name, self.replacement = obj, name, replacement

    def __enter__(self):
        self._original = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.replacement)
        return self.replacement

    def __exit__(self, *error_info):
        setattr(self.obj, self.name, self._original)
        return False


def read_text(path):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def read_bytes(path):
    with open(path, "rb") as file:
        return file.read()


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def write_bytes(path, data):
    with open(path, "wb") as file:
        file.write(data)


def is_png(path):

    return read_bytes(path)[:8] == b"\x89PNG\r\n\x1a\n"


def sample_pets():

    return [
        BorderCollie("PET-1001", "Milo", 4, "Black/White", 18.2),
        BorderCollie("PET-1002", "Ruby", 5, "Red/White", 21.3),   # above typical
        Chihuahua("PET-1003", "Peanut", 7, "Fawn", 2.4),
        Manx("PET-1004", "Tilly", 8, "Tabby", 5.6),
        Bengal("PET-1005", "Luna", 3, "Brown Spotted", 4.8),
    ]


class FileTestCase(unittest.TestCase):


    PREFIX = "a3test_"
    MISSING = "a3test_no_such_folder/"

    def setUp(self):
        PetRegistry.reset_instance()

    def path(self, name):
        return f"{self.PREFIX}{name}"

    def missing(self, name):
        return f"{self.MISSING}{name}"

    def mark_old(self, *paths):
        for path in paths:
            write_bytes(path, b"OLD")

    def make_visualizer(self, show=False):
        visualizer = PetVisualizer(output_dir=".", show=show)
        visualizer.BAR_FILE = self.path("breed_bar.png")
        visualizer.PIE_FILE = self.path("type_pie.png")
        visualizer.HIST_FILE = self.path("weight_hist.png")
        return visualizer

    def make_app(self, pets=(), auto_load=False):
        registry = PetRegistry()
        for pet in pets:
            registry.add_pet(pet)
        storage = PetStorage(self.path("Pet.txt"), self.path("Pet.json"))
        visualizer = self.make_visualizer()
        app = PetMatch(registry, storage, visualizer,
                       self.path("PetMatch_report.txt"),
                       self.path("PetAnalysis_report.txt"), auto_load=auto_load)
        return app, registry, storage, visualizer

    def run_quietly(self, func, *args, **kwargs):
        with Capture() as capture:
            result = func(*args, **kwargs)
        return result, capture.getvalue()


# ---------------------------------------------------------------------------
# Regular-expression validation
# ---------------------------------------------------------------------------

class TestPetValidator(unittest.TestCase):

    def test_valid_pet_ids(self):
        for text in ("PET-1025", "PET-0000", "PET-9999"):
            self.assertEqual(PetValidator.validate_pet_id(text), text)

    def test_invalid_pet_ids(self):
        for text in ("pet-1025", "Pet-1025", "PET-102", "PET-10255", "PET1025",
                     "PET-10A5", " PET-1025", "PET-1025 ", "PET-1025\n", "",
                     "PET-١٢٣٤", None, 1025):
            with self.subTest(text=text):
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_pet_id(text)

    def test_valid_ages(self):
        expected = {"5": 5.0, "5.5": 5.5, "0": 0.0, "0.0": 0.0,
                    "22": 22.0, "22.0": 22.0, "12.3": 12.3}
        for text, value in expected.items():
            with self.subTest(text=text):
                self.assertEqual(PetValidator.validate_age(text), value)

    def test_invalid_age_format(self):
        for text in ("5.55", "5.", ".5", "abc", "", "5,5", "-1", "+5", "5 ",
                     "1e1", "5.5.5", "\u0665", None):
            with self.subTest(text=text):
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_age(text)

    def test_age_above_22_rejected_after_format_check(self):
        for text in ("22.1", "23", "100"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(InvalidInputError, "between 0 and 22"):
                    PetValidator.validate_age(text)

    def test_age_value_checks(self):
        self.assertEqual(PetValidator.validate_age_value(22), 22.0)
        for bad in (-0.1, 22.5, "x", None, float("nan")):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_age_value(bad)

    def test_valid_weights_return_float_without_unit(self):
        self.assertEqual(PetValidator.validate_weight("21.3 kg"), 21.3)
        self.assertEqual(PetValidator.validate_weight("100.0 kg"), 100.0)
        self.assertEqual(PetValidator.validate_weight("0.5 kg"), 0.5)
        self.assertIsInstance(PetValidator.validate_weight("2.7 kg"), float)

    def test_invalid_weights(self):
        for text in ("21 kg", "21.35 kg", "21.3kg", "21.3 KG", "21.3 Kg",
                     "21.3  kg", ".5 kg", "21.3 kg ", "kg", "21.3", "", "abc",
                     "-2.0 kg", "21.3.1 kg", "21.\u0663 kg", None):
            with self.subTest(text=text):
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_weight(text)

    def test_zero_weight_has_valid_format_but_invalid_value(self):
        with self.assertRaises(InvalidInputError):
            PetValidator.validate_weight("0.0 kg")

    def test_weight_value_checks(self):
        self.assertEqual(PetValidator.validate_weight_value(3), 3.0)
        for bad in (0, -1, "x", None, float("inf"), float("nan")):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_weight_value(bad)

    def test_free_text(self):
        self.assertEqual(PetValidator.validate_name("  Milo "), "Milo")
        self.assertEqual(PetValidator.validate_colour(" Red/White"), "Red/White")
        for bad in ("", "   ", None):
            with self.assertRaises(InvalidInputError):
                PetValidator.validate_name(bad)
            with self.assertRaises(InvalidInputError):
                PetValidator.validate_colour(bad)


# ---------------------------------------------------------------------------
# Inheritance, polymorphism, breed vs individual values
# ---------------------------------------------------------------------------

class TestBreedHierarchy(unittest.TestCase):

    def test_hierarchy(self):
        self.assertTrue(issubclass(DogBreed, PetBreed))
        self.assertTrue(issubclass(CatBreed, PetBreed))
        for dog in (Chihuahua, Boxer, BorderCollie):
            self.assertTrue(issubclass(dog, DogBreed))
        for cat in (Manx, MaineCoon, Bengal):
            self.assertTrue(issubclass(cat, CatBreed))

    def test_base_class_is_abstract(self):
        with self.assertRaises(TypeError):
            PetBreed("PET-1000", "X", 1, "Red", 1.0)

    def test_individual_values_do_not_have_to_match_breed_defaults(self):
    
        ruby = BorderCollie("PET-1002", "Ruby", 5, "Red/White", 21.3)
        self.assertEqual(ruby.weight, 21.3)
        self.assertFalse(ruby.weight_in_typical_range())
        self.assertIn("outside the typical breed range", ruby.display_info())
        milo = BorderCollie("PET-1001", "Milo", 4, "Black/White", 18.2)
        self.assertTrue(milo.weight_in_typical_range())

    def test_objects_share_class_level_breed_values(self):
        a = BorderCollie("PET-1001", "A", 1, "x", 15.0)
        b = BorderCollie("PET-1002", "B", 2, "y", 19.0)
        self.assertEqual(a.TYPICAL_WEIGHT_KG, (14.0, 20.0))
        self.assertIs(a.TYPICAL_WEIGHT_KG, b.TYPICAL_WEIGHT_KG)
        self.assertNotEqual(a.weight, b.weight)

    def test_polymorphic_display_differs_by_type(self):
        outputs = {type(p).__name__: p.display_info() for p in sample_pets()}
        self.assertEqual(len(set(outputs.values())), len(outputs))
        self.assertIn("Height:", outputs["BorderCollie"])       # dog-specific
        self.assertNotIn("Height:", outputs["Manx"])
        self.assertIn("Lifespan:", outputs["Bengal"])           # concrete-level
        self.assertIn("Pet type: Cat", outputs["Manx"])

    def test_str_uses_display_info(self):
        pet = sample_pets()[0]
        self.assertEqual(str(pet), pet.display_info())

    def test_repr(self):
        self.assertEqual(repr(sample_pets()[0]), "BorderCollie('PET-1001', 'Milo')")

    def test_breed_name_and_type(self):
        pet = MaineCoon("PET-1010", "Odin", 4, "Brown", 7.8)
        self.assertEqual(pet.get_breed_name(), "Maine Coon")
        self.assertEqual(pet.get_pet_type(), "Cat")
        self.assertEqual(pet.class_name, "MaineCoon")
        self.assertEqual(Boxer.typical_weight_text(), "27-36 kg")

    def test_constructor_validates(self):
        with self.assertRaises(InvalidInputError):
            Boxer("BAD", "Rex", 3, "Fawn", 30.0)
        with self.assertRaises(InvalidInputError):
            Boxer("PET-1006", "Rex", 23, "Fawn", 30.0)
        with self.assertRaises(InvalidInputError):
            Boxer("PET-1006", "", 3, "Fawn", 30.0)
        with self.assertRaises(InvalidInputError):
            Boxer("PET-1006", "Rex", 3, "", 30.0)
        with self.assertRaises(InvalidInputError):
            Boxer("PET-1006", "Rex", 3, "Fawn", -1)

    def test_update_details(self):
        pet = Boxer("PET-1006", "Rocco", 6, "Brindle", 31.5)
        pet.update_details("Rocky", 7.5, "Fawn", 33.0)
        self.assertEqual((pet.name, pet.age, pet.colour, pet.weight),
                         ("Rocky", 7.5, "Fawn", 33.0))
        with self.assertRaises(InvalidInputError):
            pet.update_details("Rocky", 30, "Fawn", 33.0)

    def test_matches_uses_breed_defaults(self):
        self.assertTrue(Boxer.matches(pet_type="dog", coat="short", energy_level="HIGH"))
        self.assertFalse(Boxer.matches(pet_type="Cat"))
        self.assertFalse(Boxer.matches(size="Mini"))
        self.assertFalse(Boxer.matches(shedding="Heavy"))
        self.assertTrue(Boxer.matches())                       # no criteria = Any

    def test_breed_info_chain(self):
        info = Manx.breed_info()
        for text in ("Breed name: Manx", "Temperament:", "Lifespan:", "Grooming:"):
            self.assertIn(text, info)
        self.assertNotIn("Height:", info)

    def test_registered_breed_values_are_consistent_with_filters(self):
        for breed_class in BREED_CLASSES.values():
            self.assertIn(breed_class.SIZE, PetBreed.VALID_SIZES)
            self.assertIn(breed_class.COAT, PetBreed.VALID_COATS)
            self.assertIn(breed_class.ENERGY_LEVEL, PetBreed.VALID_ENERGY)
            self.assertIn(breed_class.SHEDDING, PetBreed.VALID_SHEDDING)
            low, high = breed_class.TYPICAL_WEIGHT_KG
            self.assertLess(low, high)


# ---------------------------------------------------------------------------
# Serialization / deserialization and File I/O
# ---------------------------------------------------------------------------

class TestSerialization(FileTestCase):

    def test_to_dict_has_class_name_and_individual_data_only(self):
        data = BorderCollie("PET-1002", "Ruby", 5, "Red/White", 21.3).to_dict()
        self.assertEqual(data, {"class_name": "BorderCollie", "pet_id": "PET-1002",
                                "name": "Ruby", "age": 5.0, "colour": "Red/White",
                                "weight": 21.3})

    def test_dict_round_trip_recreates_concrete_class(self):
        for pet in sample_pets():
            with self.subTest(pet=pet):
                clone = PetBreed.from_dict(json.loads(json.dumps(pet.to_dict())))
                self.assertIs(type(clone), type(pet))
                self.assertEqual(clone.to_dict(), pet.to_dict())

    def test_record_round_trip(self):
        for pet in sample_pets():
            with self.subTest(pet=pet):
                clone = PetBreed.from_record(pet.to_record())
                self.assertIs(type(clone), type(pet))
                self.assertEqual(clone.to_dict(), pet.to_dict())

    def test_from_record_example_line(self):
        pet = PetBreed.from_record("BorderCollie,PET-1001,Milo,4,Black/White,18.2".split(","))
        self.assertIsInstance(pet, BorderCollie)
        self.assertEqual((pet.age, pet.weight), (4.0, 18.2))

    def test_bad_records_raise(self):
        with self.assertRaises(ValueError):
            PetBreed.from_record(["Unicorn", "PET-1001", "A", "1", "red", "1.0"])
        with self.assertRaises(ValueError):
            PetBreed.from_record(["Manx", "PET-1001", "A"])
        with self.assertRaises(ValueError):
            PetBreed.from_record(["Manx", "PET-1001", "A", "old", "red", "1.0"])
        with self.assertRaises(KeyError):
            PetBreed.from_dict({"class_name": "Manx"})
        with self.assertRaises(ValueError):
            PetBreed.from_dict({"class_name": "Nope", "pet_id": "PET-1001",
                                "name": "A", "age": 1, "colour": "r", "weight": 1.0})

    def test_json_save_and_load_preserve_concrete_types(self):
        _, registry, storage, _ = self.make_app(sample_pets())
        storage.save_to_json(registry)
        with open(storage.json_file, "r", encoding="utf-8") as file:
            raw = json.load(file)
        self.assertEqual(raw[0]["class_name"], "BorderCollie")

        PetRegistry.reset_instance()
        fresh = PetRegistry()
        self.assertEqual(storage.load_from_json(fresh), 5)
        self.assertEqual([type(p) for p in fresh.all_pets()],
                         [type(p) for p in sample_pets()])

    def test_text_save_and_load(self):
        _, registry, storage, _ = self.make_app(sample_pets())
        storage.save_text(registry)
        with open(storage.text_file, encoding="utf-8") as file:
            first_line = file.readline().strip()
        self.assertEqual(first_line, "BorderCollie,PET-1001,Milo,4,Black/White,18.2")

        PetRegistry.reset_instance()
        fresh = PetRegistry()
        self.assertEqual(storage.load_from_text(fresh), 5)
        self.assertEqual(fresh.find_by_id("PET-1002").weight, 21.3)

    def test_commas_and_line_breaks_are_rejected_in_free_text(self):
     
        for bad in ("Tilly, Jr.", "a\nb", "a\rb"):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_name(bad)
                with self.assertRaises(InvalidInputError):
                    PetValidator.validate_colour(bad)
        with self.assertRaises(InvalidInputError):
            Manx("PET-1004", "Tilly", 8, "Black, white", 5.6)

    def test_load_prefers_json_over_text(self):
        _, registry, storage, _ = self.make_app(
            [Manx("PET-1004", "FromJSON", 8, "Tabby", 5.6)])
        storage.save_to_json(registry)
        write_text(storage.text_file,
                   "Bengal,PET-2000,FromText,3,Snow,5.0\n")

        PetRegistry.reset_instance()
        fresh = PetRegistry()
        _, output = self.run_quietly(storage.load, fresh)
        self.assertEqual([p.name for p in fresh.all_pets()], ["FromJSON"])
        self.assertIn("Pet.json", output)

    def test_load_uses_text_when_json_missing(self):
        write_text(self.path("Pet.txt"),
                   "Bengal,PET-2000,FromText,3,Snow,5.0\n\n")
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.missing("Pet.json"))
        count, _ = self.run_quietly(storage.load, registry)
        self.assertEqual(count, 1)
        self.assertIsInstance(registry.find_by_id("PET-2000"), Bengal)

    def test_load_with_no_files(self):
        registry = PetRegistry()
        storage = PetStorage(self.missing("none.txt"), self.missing("none.json"))
        count, output = self.run_quietly(storage.load, registry)
        self.assertEqual(count, 0)
        self.assertIn("empty collection", output)

    def test_malformed_text_lines_are_skipped(self):
        write_text(self.path("Pet.txt"),
                   "Bengal,PET-2000,Good,3,Snow,5.0\n"
                   "Bengal,PET-2001,TooFew\n"
                   "Dragon,PET-2002,Smaug,3,Red,5.0\n"
                   "Bengal,PET-2000,Duplicate,3,Snow,5.0\n"
                   "Bengal,PET-2003,BadAge,99,Snow,5.0\n")
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.path("Pet.json"))
        count, output = self.run_quietly(storage.load_from_text, registry)
        self.assertEqual(count, 1)
        self.assertEqual(output.count("Skipping malformed record"), 4)

    def test_malformed_json_objects_are_skipped(self):
        data = [{"class_name": "Bengal", "pet_id": "PET-2000", "name": "Good",
                 "age": 3, "colour": "Snow", "weight": 5.0},
                {"class_name": "Bengal"}, "not a dict"]
        write_text(self.path("Pet.json"), json.dumps(data))
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.path("Pet.json"))
        count, output = self.run_quietly(storage.load_from_json, registry)
        self.assertEqual(count, 1)
        self.assertEqual(output.count("Skipping malformed stored object"), 2)

    def test_unusable_json_falls_back_to_text(self):
        write_text(self.path("Pet.json"), "this is not valid JSON")
        write_text(self.path("Pet.txt"),
                   "Bengal,PET-2000,FromText,3,Snow,5.0\n")
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.path("Pet.json"))
        count, output = self.run_quietly(storage.load, registry)
        self.assertEqual(count, 1)
        self.assertIn("Falling back", output)


    def test_json_dictionary_of_pets_loads_correctly(self):
        pet_data = {
            "class_name": "Bengal", "pet_id": "PET-2000", "name": "Luna",
            "age": 3, "colour": "Snow", "weight": 5.0,
        }
        write_text(self.path("Pet.json"), json.dumps({"PET-2000": pet_data}))
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.path("Pet.json"))

        count, _ = self.run_quietly(storage.load_from_json, registry)
        self.assertEqual(count, 1)
        self.assertIsInstance(registry.find_by_id("PET-2000"), Bengal)
        self.assertEqual(registry.find_by_id("PET-2000").name, "Luna")

    def test_save_all_writes_both_files(self):
        _, registry, storage, _ = self.make_app(sample_pets())
        self.mark_old(storage.text_file, storage.json_file)
        ok, output = self.run_quietly(storage.save_all, registry)
        self.assertTrue(ok)
        self.assertIn("BorderCollie,PET-1001,Milo,4,Black/White,18.2",
                      read_text(storage.text_file))
        self.assertEqual(len(json.loads(read_text(storage.json_file))), 5)

    def test_save_all_reports_os_errors(self):
        _, registry, _, _ = self.make_app(sample_pets())
        storage = PetStorage(self.missing("Pet.txt"), self.missing("Pet.json"))
        ok, output = self.run_quietly(storage.save_all, registry)
        self.assertFalse(ok)
        self.assertIn("Could not save", output)

    def test_load_reports_unreadable_text_file(self):
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.missing("Pet.json"))
        with Replace(PetStorage, "load_from_text", Stub(PermissionError("denied"))):
            count, output = self.run_quietly(storage.load, registry)
        self.assertEqual(count, 0)
        self.assertIn("Could not read", output)


# ---------------------------------------------------------------------------
# Singleton design pattern
# ---------------------------------------------------------------------------

class TestPetRegistrySingleton(unittest.TestCase):

    def setUp(self):
        PetRegistry.reset_instance()

    def test_only_one_instance_exists(self):
        a, b = PetRegistry(), PetRegistry()
        self.assertIs(a, b)
        a.add_pet(sample_pets()[0])
        self.assertEqual(len(b), 1)           # shared state, not reset by PetRegistry()

    def test_reset_creates_a_new_instance(self):
        first = PetRegistry()
        first.add_pet(sample_pets()[0])
        PetRegistry.reset_instance()
        self.assertIsNot(PetRegistry(), first)
        self.assertEqual(len(PetRegistry()), 0)

    def test_duplicate_pet_id_rejected(self):
        registry = PetRegistry()
        registry.add_pet(Manx("PET-1004", "Tilly", 8, "Tabby", 5.6))
        with self.assertRaises(DuplicatePetError):
            registry.add_pet(Bengal("PET-1004", "Luna", 3, "Snow", 5.0))
        self.assertEqual(len(registry), 1)

    def test_find_search_and_delete(self):
        registry = PetRegistry()
        for pet in sample_pets():
            registry.add_pet(pet)
        self.assertEqual(registry.find_by_id(" pet-1002 ").name, "Ruby")
        self.assertIsNone(registry.find_by_id("PET-9999"))
        self.assertEqual([p.name for p in registry.find_by_name("MIL")], ["Milo"])
        self.assertEqual(registry.find_by_name(""), [])
        self.assertEqual([p.name for p in registry.search("PET-1003")], ["Peanut"])
        self.assertEqual([p.name for p in registry.search("ruby")], ["Ruby"])
        self.assertEqual(registry.search("zzz"), [])

        self.assertTrue(registry.delete_pet("PET-1001"))
        self.assertFalse(registry.delete_pet("PET-1001"))
        self.assertEqual(len(registry), 4)

    def test_search_does_not_duplicate_results(self):
        registry = PetRegistry()
        # A pet whose name equals another pet's ID text
        registry.add_pet(Manx("PET-1004", "PET-1004", 8, "Tabby", 5.6))
        self.assertEqual(len(registry.search("PET-1004")), 1)

    def test_is_id_taken_can_ignore_a_pet(self):
        registry = PetRegistry()
        pet = sample_pets()[0]
        registry.add_pet(pet)
        self.assertTrue(registry.is_id_taken("PET-1001"))
        self.assertFalse(registry.is_id_taken("PET-1001", ignore=pet))

    def test_all_pets_returns_a_copy(self):
        registry = PetRegistry()
        registry.add_pet(sample_pets()[0])
        registry.all_pets().clear()
        self.assertEqual(len(registry), 1)
        registry.clear()
        self.assertEqual(len(registry), 0)


# ---------------------------------------------------------------------------
# Analysis and visualisation
# ---------------------------------------------------------------------------

class TestAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = PetAnalyzer(sample_pets())

    def test_counts(self):
        self.assertEqual(self.analyzer.total_pets(), 5)
        self.assertEqual(self.analyzer.count_by_type(), {"Cat": 2, "Dog": 3})
        breeds = self.analyzer.count_by_breed()
        self.assertEqual(list(breeds)[0], "Border Collie")      # largest first
        self.assertEqual(breeds["Border Collie"], 2)
        self.assertEqual(sum(breeds.values()), 5)

    def test_weights_and_averages(self):
        self.assertEqual(self.analyzer.weights(), [18.2, 21.3, 2.4, 5.6, 4.8])
        self.assertAlmostEqual(self.analyzer.average_weight(), 10.46)
        self.assertAlmostEqual(self.analyzer.average_age(), 5.4)
        by_type = self.analyzer.average_weight_by_type()
        self.assertAlmostEqual(by_type["Dog"], (18.2 + 21.3 + 2.4) / 3)
        self.assertAlmostEqual(by_type["Cat"], 5.2)
        self.assertAlmostEqual(
            self.analyzer.average_weight_by_breed()["Border Collie"], 19.75)

    def test_pets_outside_typical_range(self):
        outside = self.analyzer.pets_outside_typical_weight()
        self.assertEqual([p.name for p in outside], ["Ruby"])

    def test_report_contents(self):
        report = self.analyzer.build_report(["a.png", "b.png"])
        for text in ("Total number of pets: 5", "Dog: 3 (60%)", "Cat: 2 (40%)",
                     "Border Collie: 2", "Average weight (all pets): 10.5 kg",
                     "PET-1002 Ruby", "a.png", "b.png"):
            self.assertIn(text, report)

    def test_report_without_figures(self):
        self.assertIn("None generated yet", self.analyzer.build_report())

    def test_empty_collection(self):
        empty = PetAnalyzer([])
        self.assertEqual(empty.total_pets(), 0)
        self.assertEqual(empty.average_weight(), 0.0)
        self.assertEqual(empty.average_age(), 0.0)
        self.assertIn("No individual pets", empty.build_report())

    def test_report_when_every_pet_is_in_range(self):
        report = PetAnalyzer([sample_pets()[0]]).build_report()
        self.assertIn("  None", report)


class TestVisualizer(FileTestCase):

    def test_all_three_figures_are_saved(self):
        visualizer = self.make_visualizer()
        self.mark_old(self.path("breed_bar.png"), self.path("type_pie.png"),
                      self.path("weight_hist.png"))
        paths = visualizer.generate_all(PetAnalyzer(sample_pets()))
        self.assertEqual(len(paths), 3)
        for path in paths:
            self.assertTrue(is_png(path))
        self.assertEqual(visualizer.generated_files,
                         [visualizer.BAR_FILE, visualizer.PIE_FILE,
                          visualizer.HIST_FILE])

    def test_regenerating_does_not_duplicate_file_names(self):
        visualizer = self.make_visualizer()
        analyzer = PetAnalyzer(sample_pets())
        visualizer.bar_breed_counts(analyzer)
        visualizer.bar_breed_counts(analyzer)
        self.assertEqual(visualizer.generated_files, [visualizer.BAR_FILE])

    def test_figure_is_displayed_when_show_is_enabled(self):
        visualizer = self.make_visualizer(show=True)
        with Replace(A3.plt, "show", Stub()) as show_stub:
            visualizer.pie_type_distribution(PetAnalyzer(sample_pets()))
            visualizer.histogram_weights(PetAnalyzer(sample_pets()), show=False)
        self.assertEqual(show_stub.call_count, 1)

    def test_empty_collection_is_rejected(self):
        visualizer = self.make_visualizer()
        with self.assertRaises(ValueError):
            visualizer.histogram_weights(PetAnalyzer([]))


# ---------------------------------------------------------------------------
# PetMatch recommendation and reports
# ---------------------------------------------------------------------------

class TestPetMatch(FileTestCase):

    def test_matching_uses_breed_defaults(self):
        app, *_ = self.make_app()
        names = [b.BREED_NAME for b in app.find_matching_breeds(
            {"pet_type": "Dog", "coat": "Short", "energy_level": "High"})]
        self.assertEqual(names, ["Boxer"])
        cats = [b.BREED_NAME for b in app.find_matching_breeds(
            {"pet_type": "Cat", "size": "Medium"})]
        self.assertEqual(cats, ["Manx", "Bengal"])

    def test_report_is_displayed_and_saved(self):
        app, *_ = self.make_app()
        matched, output = self.run_quietly(
            app.generate_report, {"pet_type": "Dog", "size": "Medium", "coat": "Short"})
        self.assertEqual([b.BREED_NAME for b in matched], ["Boxer"])
        with open(app.report_file, encoding="utf-8") as file:
            text = file.read()
        self.assertIn("Breed name: Boxer", text)
        self.assertIn("pet type=Dog", text)
        self.assertIn("saved to", output)

    def test_report_records_when_nothing_matches(self):
        app, *_ = self.make_app()
        matched, _ = self.run_quietly(
            app.generate_report, {"pet_type": "Dog", "size": "Giant", "coat": "Long"})
        self.assertEqual(matched, [])
        with open(app.report_file, encoding="utf-8") as file:
            self.assertIn("No breed matched", file.read())

    def test_report_save_error_is_handled(self):
        app, *_ = self.make_app()
        app.report_file = self.missing("r.txt")
        _, output = self.run_quietly(app.generate_report, {"pet_type": "Cat"})
        self.assertIn("Could not save", output)

    def test_analysis_report_is_saved_with_figure_names(self):
        app, _, _, visualizer = self.make_app(sample_pets())
        visualizer.generate_all(PetAnalyzer(sample_pets()))
        text, _ = self.run_quietly(app.generate_analysis_report)
        with open(app.analysis_file, encoding="utf-8") as file:
            saved = file.read()
        self.assertEqual(text, saved)
        self.assertIn("Total number of pets: 5", saved)
        self.assertIn(visualizer.BAR_FILE, saved)


# ---------------------------------------------------------------------------
# Menu behaviour (input() is replaced by a scripted list of answers)
# ---------------------------------------------------------------------------

class TestMenu(FileTestCase):

    def run_menu(self, app, inputs):
        with FakeInput(inputs):
            _, output = self.run_quietly(app.menu)
        return output

    def test_exit_is_case_insensitive_and_saves_both_files(self):
        for word in ("X", "x", "EXIT", "Exit"):
            app, _, storage, _ = self.make_app(sample_pets())
            self.mark_old(storage.text_file, storage.json_file)
            output = self.run_menu(app, [word])
            self.assertIn("Thank you", output)
            self.assertEqual(len(json.loads(read_text(storage.json_file))), 5)
            PetRegistry.reset_instance()
        self.assertEqual(len(read_text(storage.text_file).splitlines()), 5)

    def test_invalid_menu_choice_and_eof(self):
        app, *_ = self.make_app()
        output = self.run_menu(app, ["abc", "42", "", EOFError()])
        self.assertEqual(output.count("Invalid choice"), 3)
        self.assertIn("Input closed", output)

    def test_keyboard_interrupt_exits_cleanly(self):
        app, *_ = self.make_app()
        output = self.run_menu(app, [KeyboardInterrupt()])
        self.assertIn("Thank you", output)

    def test_view_all_pets_polymorphic(self):
        app, *_ = self.make_app(sample_pets())
        output = self.run_menu(app, ["1", "x"])
        self.assertIn("ALL PETS (5)", output)
        for cls_name in ("BorderCollie", "Chihuahua", "Manx", "Bengal"):
            self.assertIn(f"Class: {cls_name}", output)

    def test_view_all_when_empty(self):
        app, *_ = self.make_app()
        self.assertIn("No pets are stored", self.run_menu(app, ["1", "x"]))

    def test_search_by_id_and_by_name(self):
        app, *_ = self.make_app(sample_pets())
        output = self.run_menu(app, ["2", "PET-1003", "2", "luna", "2", "nobody", "x"])
        self.assertIn("Name: Peanut", output)
        self.assertIn("Name: Luna", output)
        self.assertIn("No pet found", output)

    def test_create_pet_with_validation_and_duplicates(self):
        app, registry, *_ = self.make_app(sample_pets())
        inputs = [
            "3",
            "dragon", "99", "2",          # invalid breed name / number, then "Boxer"
            "PET-1001",                   # duplicate ID
            "pet-2000", "PET-200",        # invalid formats
            "PET-2000",
            "",  "Rex",                   # blank name rejected
            "23", "22.1", "5.55", "5.5",  # age above 22 / bad format
            "",  "Fawn",                  # blank colour rejected
            "30 kg", "30.0kg", "30.0 KG", "45.5 kg",   # weight outside typical range
            "x"]
        output = self.run_menu(app, inputs)
        self.assertIn("is not an available breed", output)
        self.assertIn("already in use", output)
        self.assertIn("Invalid Pet ID", output)
        self.assertIn("Name cannot be blank", output)
        self.assertIn("Age must be between 0 and 22", output)
        self.assertIn("Invalid age", output)
        self.assertIn("Colour cannot be blank", output)
        self.assertIn("Invalid weight", output)
        self.assertIn("Pet created successfully", output)
        pet = registry.find_by_id("PET-2000")
        self.assertIsInstance(pet, Boxer)
        self.assertEqual((pet.age, pet.weight), (5.5, 45.5))     # outside typical: allowed
        self.assertFalse(pet.weight_in_typical_range())

    def test_choose_breed_by_class_name_and_breed_name(self):
        app, *_ = self.make_app()
        with FakeInput(["maine coon"]):
            self.assertIs(self.run_quietly(app._choose_breed_class)[0], MaineCoon)
        with FakeInput(["BorderCollie"]):
            self.assertIs(self.run_quietly(app._choose_breed_class)[0], BorderCollie)
        with FakeInput(["1"]):
            self.assertIs(self.run_quietly(app._choose_breed_class)[0], Chihuahua)

    def test_modify_pet(self):
        app, registry, *_ = self.make_app(sample_pets())
        inputs = ["4", "PET-1002",
                  "PET-1001", "BAD", "PET-3000",      # duplicate, bad format, ok
                  "Rubes",
                  "30", "6",                          # age too high, then ok
                  "",                                 # keep colour
                  "20 kg", "19.5 kg",
                  "x"]
        output = self.run_menu(app, inputs)
        self.assertIn("Pet updated successfully", output)
        pet = registry.find_by_id("PET-3000")
        self.assertEqual((pet.name, pet.age, pet.colour, pet.weight),
                         ("Rubes", 6.0, "Red/White", 19.5))
        self.assertIsNone(registry.find_by_id("PET-1002"))

    def test_modify_keeps_everything_when_all_blank(self):
        app, registry, *_ = self.make_app(sample_pets())
        before = registry.find_by_id("PET-1001").to_dict()
        self.run_menu(app, ["4", "PET-1001", "", "", "", "", "", "x"])
        self.assertEqual(registry.find_by_id("PET-1001").to_dict(), before)

    def test_modify_unknown_pet(self):
        app, *_ = self.make_app(sample_pets())
        self.assertIn("No pet found", self.run_menu(app, ["4", "PET-9999", "x"]))

    def test_delete_pet_with_confirmation(self):
        app, registry, *_ = self.make_app(sample_pets())
        self.run_menu(app, ["5", "PET-1001", "n", "x"])
        self.assertIsNotNone(registry.find_by_id("PET-1001"))
        output = self.run_menu(app, ["5", "PET-1001", "Y", "x"])
        self.assertIn("deleted successfully", output)
        self.assertIsNone(registry.find_by_id("PET-1001"))
        self.assertIn("No pet found", self.run_menu(app, ["5", "PET-1001", "x"]))

    def test_recommendation_menu(self):
        app, *_ = self.make_app()
        self.mark_old(app.report_file)
        inputs = ["6", "bird", "Dog",
                  "Tiny", "", "", "",            # one invalid, nothing valid -> retry
                  "Medium", "short", "", "",     # two valid preferences
                  "x"]
        output = self.run_menu(app, inputs)
        self.assertIn("Invalid entry 'bird'", output)
        self.assertIn("'Tiny' is not a valid size", output)
        self.assertIn("Only 0 valid additional preference(s)", output)
        self.assertIn("Breed name: Boxer", output)
        self.assertIn("Breed name: Boxer", read_text(app.report_file))

    def test_analysis_and_figures_menus(self):
        app, _, _, visualizer = self.make_app(sample_pets())
        output = self.run_menu(app, ["7", "8", "1", "8", "2", "8", "3", "8", "4",
                                     "8", "9", "x"])
        self.assertIn("Total number of pets: 5", output)
        self.assertIn("Invalid choice.", output)
        self.assertEqual(len(visualizer.generated_files), 3)
        self.assertEqual(output.count("Figure saved to"), 6)

    def test_figures_menu_with_no_pets(self):
        app, *_ = self.make_app()
        self.assertIn("nothing to visualise", self.run_menu(app, ["8", "x"]))

    def test_export_analysis_creates_figures_when_needed(self):
        app, _, _, visualizer = self.make_app(sample_pets())
        output = self.run_menu(app, ["9", "x"])
        self.assertIn("Analysis report saved", output)
        with open(app.analysis_file, encoding="utf-8") as file:
            text = file.read()
        for name in (visualizer.BAR_FILE, visualizer.PIE_FILE,
                     visualizer.HIST_FILE):
            self.assertIn(name, text)

    def test_export_analysis_when_empty(self):
        app, *_ = self.make_app()
        self.run_menu(app, ["9", "x"])
        with open(app.analysis_file, encoding="utf-8") as file:
            self.assertIn("No individual pets", file.read())

    def test_required_and_choice_helpers(self):
        app, *_ = self.make_app()
        with FakeInput(["", "  hello "]):
            self.assertEqual(self.run_quietly(app._read_required, "? ")[0], "hello")
        with FakeInput(["cow", "CAT"]):
            self.assertEqual(
                self.run_quietly(app._read_choice, "? ", ("Dog", "Cat"))[0], "Cat")

    def test_startup_loads_pet_txt_when_no_json(self):
        write_text(self.path("Pet.txt"), "BorderCollie,PET-1001,Milo,4,Black/White,18.2\n")
        registry = PetRegistry()
        storage = PetStorage(self.path("Pet.txt"), self.missing("Pet.json"))
        self.run_quietly(PetMatch, registry, storage, self.make_visualizer(),
                         auto_load=True)
        self.assertEqual(len(registry), 1)
        self.assertIsInstance(registry.find_by_id("PET-1001"), BorderCollie)

    def test_default_construction_uses_singleton_registry(self):
        with Replace(PetStorage, "load", Stub()) as load_stub:
            app = PetMatch()
        self.assertIs(app._registry, PetRegistry())
        self.assertEqual(load_stub.call_count, 1)

    def test_main_runs_the_menu(self):
        with Replace(PetMatch, "__init__", Stub()), \
                Replace(PetMatch, "menu", Stub()) as menu_stub:
            A3.main()
        self.assertEqual(menu_stub.call_count, 1)

    def test_fake_input_reports_unexpected_calls_and_restores_input(self):
        with FakeInput(["a"]):
            self.assertEqual(A3.input(), "a")
            with self.assertRaises(AssertionError):
                A3.input()
        self.assertFalse(hasattr(A3, "input"))

    def test_format_options(self):
        self.assertEqual(A3.format_options(("Dog", "Cat")), "Dog/Cat")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
