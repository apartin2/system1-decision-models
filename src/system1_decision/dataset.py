"""CLINC150 (clinc_oos) domain dataset loader, label-phrasing variants, and CI mock dataset."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable
import urllib.request

import numpy as np

from system1_decision.contracts import ChoiceSpec, OptionSpec

CLINC_DATA_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"

DOMAIN_ORDER: list[str] = [
    "banking",
    "credit_cards",
    "kitchen_and_dining",
    "home",
    "auto_and_commute",
    "travel",
    "utility",
    "work",
    "small_talk",
    "meta",
]

DOMAIN_INTENTS: dict[str, list[str]] = {
    "banking": [
        "freeze_account", "routing", "pin_change", "bill_due", "pay_bill",
        "account_blocked", "interest_rate", "min_payment", "bill_balance", "transfer",
        "order_checks", "balance", "spending_history", "transactions", "report_fraud",
    ],
    "credit_cards": [
        "replacement_card_duration", "expiration_date", "damaged_card", "improve_credit_score",
        "report_lost_card", "card_declined", "credit_limit_change", "apr", "redeem_rewards",
        "credit_limit", "rewards_balance", "application_status", "credit_score", "new_card",
        "international_fees",
    ],
    "kitchen_and_dining": [
        "food_last", "confirm_reservation", "how_busy", "ingredients_list", "calories",
        "nutrition_info", "recipe", "restaurant_reviews", "restaurant_reservation",
        "meal_suggestion", "restaurant_suggestion", "cancel_reservation",
        "ingredient_substitution", "cook_time", "accept_reservations",
    ],
    "home": [
        "what_song", "play_music", "todo_list_update", "reminder", "reminder_update",
        "calendar_update", "order_status", "update_playlist", "shopping_list", "calendar",
        "next_song", "order", "todo_list", "shopping_list_update", "smart_home",
    ],
    "auto_and_commute": [
        "current_location", "oil_change_when", "oil_change_how", "uber", "traffic",
        "tire_pressure", "schedule_maintenance", "gas", "mpg", "distance",
        "directions", "last_maintenance", "gas_type", "tire_change", "jump_start",
    ],
    "travel": [
        "plug_type", "travel_notification", "translate", "flight_status", "international_visa",
        "timezone", "exchange_rate", "travel_suggestion", "travel_alert", "vaccines",
        "lost_luggage", "book_flight", "book_hotel", "carry_on", "car_rental",
    ],
    "utility": [
        "weather", "alarm", "date", "find_phone", "share_location",
        "timer", "make_call", "calculator", "definition", "measurement_conversion",
        "flip_coin", "spelling", "time", "roll_dice", "text",
    ],
    "work": [
        "pto_request_status", "next_holiday", "insurance_change", "insurance", "meeting_schedule",
        "payday", "taxes", "income", "rollover_401k", "pto_balance",
        "pto_request", "w2", "schedule_meeting", "direct_deposit", "pto_used",
    ],
    "small_talk": [
        "who_made_you", "meaning_of_life", "who_do_you_work_for", "do_you_have_pets",
        "what_are_your_hobbies", "fun_fact", "what_is_your_name", "where_are_you_from",
        "goodbye", "thank_you", "greeting", "tell_joke", "are_you_a_bot",
        "how_old_are_you", "what_can_i_ask_you",
    ],
    "meta": [
        "change_speed", "user_name", "whisper_mode", "yes", "change_volume",
        "no", "change_language", "repeat", "change_accent", "cancel",
        "sync_device", "change_user_name", "change_ai_name", "reset_settings", "maybe",
    ],
}

INTENT_TO_DOMAIN: dict[str, str] = {
    intent: domain
    for domain, intents in DOMAIN_INTENTS.items()
    for intent in intents
}

LABEL_PHRASINGS: dict[str, dict[str, str]] = {
    "terse": {
        "banking": "banking and checking accounts",
        "credit_cards": "credit cards and rewards",
        "kitchen_and_dining": "cooking, recipes, and dining out",
        "home": "home smart devices, reminders, lists, and music",
        "auto_and_commute": "automotive maintenance, driving, and rideshare",
        "travel": "flights, hotels, currency exchange, and international travel",
        "utility": "weather, alarms, timers, math, calls, and device utilities",
        "work": "workplace HR, payroll, PTO, insurance, and meetings",
        "small_talk": "casual small talk, greetings, and jokes",
        "meta": "assistant voice, volume, language, and conversation settings",
    },
    "descriptive": {
        "banking": "Retail banking inquiries about account balances, transfers, routing numbers, bill pay, fraud alerts, and frozen accounts.",
        "credit_cards": "Credit card servicing including APR, credit score, credit limit changes, card declined errors, lost cards, and rewards redemption.",
        "kitchen_and_dining": "Food and dining queries covering recipes, calories, ingredient substitutions, cooking times, and restaurant reservations or reviews.",
        "home": "Personal home organization and media requests such as smart-home controls, shopping and todo lists, reminders, calendar, orders, and playing music.",
        "auto_and_commute": "Vehicle care and commuting assistance covering oil changes, tire pressure, fuel, traffic, directions, distance, and ordering a ride.",
        "travel": "Trip planning and travel logistics including flights, hotels, car rentals, baggage, visas, vaccines, translation, plug adapters, and exchange rates.",
        "utility": "Everyday assistant tools like checking weather, setting alarms or timers, making phone calls, sending texts, unit conversions, definitions, and spelling.",
        "work": "Employee HR and workplace administration including PTO balances and requests, W-2 tax forms, direct deposit, payday, health insurance, 401k, and scheduling meetings.",
        "small_talk": "Conversational chitchat, greetings, thank-yous, jokes, fun facts, and questions about the AI assistant's identity or hobbies.",
        "meta": "Meta-commands controlling the assistant itself such as speaking speed, volume, whisper mode, accent, language, yes/no confirmation, repeat, cancel, or reset.",
    },
    "rubric": {
        "banking": "The user wants help managing a bank account, checking balances or transactions, transferring money, paying bills, ordering checks, or reporting banking fraud.",
        "credit_cards": "The user asks about a credit card issue such as a declined payment, lost or damaged card, APR interest rates, international fees, rewards points, or credit limits.",
        "kitchen_and_dining": "The user asks about preparing food, nutrition or calories, ingredients, restaurant availability, or booking and canceling dining reservations.",
        "home": "The user wants to manage daily household items: controlling smart home devices, updating reminders, calendar events, shopping or to-do lists, online orders, or music playback.",
        "auto_and_commute": "The user needs help with a car or local commute: fuel, oil or tire maintenance, jump-starting, traffic conditions, turn-by-turn directions, or booking an Uber.",
        "travel": "The user is planning or taking a trip and asks about flights, hotels, rental cars, lost luggage, travel alerts, visas, vaccines, currency exchange, or language translation.",
        "utility": "The user asks the device to run a quick utility action: weather forecast, alarm, timer, call, text message, calculator, spelling, dictionary definition, or coin flip.",
        "work": "The user asks an employment, payroll, benefits, or office scheduling question: PTO, holidays, payday, direct deposit, taxes or W-2, 401k rollover, or work meetings.",
        "small_talk": "The user is making social conversation rather than requesting a task: greeting, thanking, saying goodbye, asking for a joke, or asking personal questions about the bot.",
        "meta": "The user is giving a meta-instruction about how the assistant should behave right now: adjusting speed, volume, accent, or name, repeating, confirming yes/no, or canceling.",
    },
}


def build_domain_choice_spec(
    phrasing: str = "descriptive",
    abstain_threshold: float = 0.70,
) -> ChoiceSpec:
    """Create the 10-domain CLINC150 ChoiceSpec under a chosen phrasing rubric."""
    if phrasing not in LABEL_PHRASINGS:
        raise ValueError(f"Unknown phrasing '{phrasing}'. Expected one of {list(LABEL_PHRASINGS)}")
    mapping = LABEL_PHRASINGS[phrasing]
    return ChoiceSpec(
        name="domain_route",
        options=[OptionSpec(key=d, description=mapping[d]) for d in DOMAIN_ORDER],
        abstain_threshold=abstain_threshold,
    )


@dataclass
class DatasetSplit:
    texts: list[str]
    y_domain: np.ndarray  # integer index into DOMAIN_ORDER, -1 for OOS
    is_oos: np.ndarray    # 1 if out-of-scope else 0
    raw_intents: list[str]


def ensure_clinc150_downloaded(data_dir: Path) -> Path:
    """Download and cache CLINC150 data_full.json if not already present."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "clinc150_full.json"
    if not target.exists():
        urllib.request.urlretrieve(CLINC_DATA_URL, target)
    return target


def _parse_clinc_records(records: Iterable[list[str]]) -> DatasetSplit:
    domain_to_idx = {d: i for i, d in enumerate(DOMAIN_ORDER)}
    texts: list[str] = []
    y_list: list[int] = []
    oos_list: list[int] = []
    raw_intents: list[str] = []

    for text, intent in records:
        texts.append(text)
        raw_intents.append(intent)
        if intent == "oos":
            y_list.append(-1)
            oos_list.append(1)
        else:
            if intent not in INTENT_TO_DOMAIN:
                raise ValueError(f"Unmapped CLINC150 intent: {intent}")
            y_list.append(domain_to_idx[INTENT_TO_DOMAIN[intent]])
            oos_list.append(0)

    return DatasetSplit(
        texts=texts,
        y_domain=np.asarray(y_list, dtype=np.int64),
        is_oos=np.asarray(oos_list, dtype=np.int64),
        raw_intents=raw_intents,
    )


def load_clinc150_domains(data_dir: Path | str = "data") -> dict[str, DatasetSplit]:
    """Load official CLINC150 train / val / test splits mapped to the 10 business domains + OOS."""
    path = ensure_clinc150_downloaded(Path(data_dir))
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    # Combine official train (in-scope) and val/test (in-scope + oos)
    return {
        "train": _parse_clinc_records(raw["train"]),
        "val": _parse_clinc_records(raw["val"] + raw.get("oos_val", [])),
        "test": _parse_clinc_records(raw["test"] + raw.get("oos_test", [])),
    }


def stratified_subset(
    split: DatasetSplit,
    per_domain: int = 50,
    oos_count: int = 100,
    seed: int = 42,
) -> DatasetSplit:
    """Select a deterministic stratified subset preserving both domains and OOS queries."""
    rng = np.random.default_rng(seed)
    chosen_indices: list[int] = []

    for d_idx in range(len(DOMAIN_ORDER)):
        cand = np.where((split.is_oos == 0) & (split.y_domain == d_idx))[0]
        take = min(per_domain, len(cand))
        picked = rng.choice(cand, size=take, replace=False)
        chosen_indices.extend(picked.tolist())

    oos_cand = np.where(split.is_oos == 1)[0]
    if oos_count > 0 and len(oos_cand) > 0:
        take_oos = min(oos_count, len(oos_cand))
        picked_oos = rng.choice(oos_cand, size=take_oos, replace=False)
        chosen_indices.extend(picked_oos.tolist())

    rng.shuffle(chosen_indices)
    return DatasetSplit(
        texts=[split.texts[i] for i in chosen_indices],
        y_domain=split.y_domain[chosen_indices],
        is_oos=split.is_oos[chosen_indices],
        raw_intents=[split.raw_intents[i] for i in chosen_indices],
    )


def sample_few_shot_indices(
    train_split: DatasetSplit,
    shots_per_domain: int,
    seed: int = 42,
) -> np.ndarray:
    """Sample k labeled examples per in-scope domain deterministically."""
    rng = np.random.default_rng(seed)
    indices: list[int] = []
    for d_idx in range(len(DOMAIN_ORDER)):
        cand = np.where((train_split.is_oos == 0) & (train_split.y_domain == d_idx))[0]
        take = min(shots_per_domain, len(cand))
        picked = rng.choice(cand, size=take, replace=False)
        indices.extend(picked.tolist())
    rng.shuffle(indices)
    return np.asarray(indices, dtype=np.int64)


def make_offline_test_dataset(n_per_class: int = 12, seed: int = 42) -> dict[str, DatasetSplit]:
    """Generate a tiny deterministic offline dataset strictly for CI unit tests."""
    templates = {
        "banking": [
            "what is my checking account balance right now",
            "transfer fifty dollars to my savings account",
            "what is the routing number for direct deposit",
            "freeze my bank account immediately for fraud",
        ],
        "travel": [
            "check the flight status for united 412",
            "what is the exchange rate for euros today",
            "do i need a visa or vaccines for brazil",
            "book a hotel room near downtown seattle",
        ],
        "work": [
            "how many pto days do i have remaining",
            "download my w2 tax form for this year",
            "when is our next company holiday payday",
            "schedule a team meeting for tomorrow morning",
        ],
    }
    oos_examples = [
        "explain the theory of plate tectonics in detail",
        "who won the world series in nineteen eighty six",
        "write a poem about purple elephants in space",
    ]
    rng = np.random.default_rng(seed)
    keys = ["banking", "travel", "work"]

    def _build(include_oos: bool) -> DatasetSplit:
        texts, y_vals, oos_vals, raw_int = [], [], [], []
        for idx, k in enumerate(keys):
            base = templates[k]
            for j in range(n_per_class):
                texts.append(f"{base[j % len(base)]} variant {int(rng.integers(0, 1000))}")
                y_vals.append(idx)
                oos_vals.append(0)
                raw_int.append(k)
        if include_oos:
            for j in range(max(3, n_per_class // 2)):
                texts.append(f"{oos_examples[j % len(oos_examples)]} query {j}")
                y_vals.append(-1)
                oos_vals.append(1)
                raw_int.append("oos")
        return DatasetSplit(
            texts=texts,
            y_domain=np.asarray(y_vals, dtype=np.int64),
            is_oos=np.asarray(oos_vals, dtype=np.int64),
            raw_intents=raw_int,
        )

    return {
        "train": _build(include_oos=False),
        "val": _build(include_oos=True),
        "test": _build(include_oos=True),
    }
