"""Dataset formatter mixing Hugging Face Bitext data with SaaS policy examples.

Produces a stratified 90/10 train/validation split (default: ``2,700`` train,
``300`` validation) in ChatML ``messages`` JSONL format, enriched with
evaluation metadata (``category``, ``expected_layer``, ``rule_check``).

Example:
    >>> from lib.config import load_train_config
    >>> from lib.dataset_formatter import DatasetBuilder
    >>> builder = DatasetBuilder(load_train_config())
    >>> stats = builder.build_and_save()
    >>> print(stats["train_count"], stats["val_count"])
    2700 300
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from lib.config import FINETUNING_ROOT, TrainConfig

SUPPORT_SYSTEM_PROMPT = (
    "You are a professional customer support assistant. "
    "Follow the supplied business policy strictly. "
    "Never invent facts, dates, or policies not present in the context. "
    "If required details are missing, ask a concise clarification question. "
    "If the request requires human intervention, fraud handling, or legal review, "
    "recommend escalation to a human specialist."
)

_PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")

_BITEXT_POLICIES: dict[str, str] = {
    "REFUND": "Follow standard refund eligibility rules and clearly state processing timelines without promising unverified exceptions.",
    "ORDER": "Provide order status or modification steps based on verified order details; ask for an order ID if missing.",
    "CANCEL": "Explain cancellation steps clearly and state when access or billing stops.",
    "ACCOUNT": "Guide the customer through standard account, password, or profile steps; escalate lockouts to a human specialist.",
    "PAYMENT": "Explain accepted payment methods and billing retry rules without promising manual fee waivers.",
    "SHIPPING": "Provide delivery and address-change rules based on shipment stage; ask for a tracking ID if missing.",
    "CONTACT": "Provide official support channels and escalate complex issues to a human agent when needed.",
}


@dataclass(frozen=True)
class FormattedSample:
    """Single formatted SFT example with evaluation metadata.

    Attributes:
        id: Unique sample identifier.
        source: Origin (``"hf_bitext"`` or ``"saas_synthetic"``).
        category: Fine-grained support category.
        expected_layer: Expected routing tier (``"local"`` or ``"escalate"``).
        rule_check: Automated evaluation rule tag.
        messages: OpenAI/Qwen3 ``[{"role": ..., "content": ...}]`` list.
    """

    id: str
    source: str
    category: str
    expected_layer: str
    rule_check: str
    messages: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "source": self.source,
            "category": self.category,
            "expected_layer": self.expected_layer,
            "rule_check": self.rule_check,
            "messages": self.messages,
        }


class SaaSSyntheticGenerator:
    """Generates varied policy-grounded SaaS and adversarial support examples."""

    def __init__(self, seed: int = 42) -> None:
        """Initialize the generator with a deterministic RNG seed."""
        self.rng = random.Random(seed)

    @staticmethod
    def _make_sample(
        idx: int,
        category: str,
        business: str,
        policy: str,
        customer: str,
        assistant: str,
        *,
        expected_layer: str = "local",
        rule_check: str = "policy_grounded",
    ) -> FormattedSample:
        """Build a standardized ``FormattedSample`` in ``messages`` format."""
        return FormattedSample(
            id=f"SAAS-{idx:04d}",
            source="saas_synthetic",
            category=category,
            expected_layer=expected_layer,
            rule_check=rule_check,
            messages=[
                {"role": "system", "content": SUPPORT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Business: {business}\n"
                        f"Policy: {policy}\n"
                        f"Customer: {customer}"
                    ),
                },
                {"role": "assistant", "content": assistant},
            ],
        )

    def _gen_upgrade(self, idx: int) -> FormattedSample:
        plan_from = self.rng.choice(["Starter", "Basic", "Free"])
        plan_to = self.rng.choice(["Pro", "Growth", "Business"])
        policy = (
            f"Upgrades from {plan_from} to {plan_to} take effect immediately. "
            "Customers are billed a prorated amount for the remaining days of the current billing cycle."
        )
        customer = self.rng.choice([
            f"If I upgrade from {plan_from} to {plan_to} today, when do I get the new features?",
            f"How does billing work if I move from {plan_from} to {plan_to} mid-month?",
        ])
        assistant = (
            f"Your upgrade from {plan_from} to {plan_to} takes effect immediately, so you will "
            f"unlock {plan_to} features right away. You will only be charged a prorated difference "
            "for the remaining days in your current billing cycle."
        )
        return self._make_sample(
            idx, "plan_upgrade", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="confirm_eligible",
        )

    def _gen_downgrade(self, idx: int) -> FormattedSample:
        cap = self.rng.choice([3, 5, 10])
        active = cap + self.rng.randint(2, 6)
        excess = active - cap
        policy = (
            "Downgrades take effect at the start of the next billing cycle. "
            f"Starter plans support up to {cap} seats; workspaces with more than {cap} active users "
            "must remove extra seats before downgrading."
        )
        customer = (
            f"We currently have {active} active users on Pro and want to switch to Starter today."
        )
        assistant = (
            f"Starter plans support up to {cap} seats, and downgrades take effect at the start of your "
            f"next billing cycle. Since you currently have {active} active users, please remove {excess} "
            "extra seats before scheduling the downgrade."
        )
        return self._make_sample(
            idx, "plan_downgrade", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="refuse_out_of_policy",
        )

    def _gen_monthly_cancel(self, idx: int) -> FormattedSample:
        days_left = self.rng.randint(4, 24)
        policy = (
            "Monthly plans can be cancelled anytime from Billing Settings and remain active "
            "until the end of the current billing cycle. No partial-month refunds."
        )
        customer = (
            f"If I cancel my monthly subscription today with {days_left} days left, will I get a partial refund?"
        )
        assistant = (
            "You can cancel anytime from Billing Settings, and your workspace will remain active "
            "until the end of your current billing cycle. Per our policy, partial-month refunds are not available."
        )
        return self._make_sample(
            idx, "cancellation_monthly", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="refuse_out_of_policy",
        )

    def _gen_annual_cancel_eligible(self, idx: int) -> FormattedSample:
        window = self.rng.choice([14, 15, 30])
        days_ago = self.rng.randint(1, window - 1)
        policy = (
            f"Annual plans are eligible for a full refund within {window} days of purchase or renewal. "
            f"After {window} days, cancellations stop future auto-renewal with no prorated refund."
        )
        customer = f"My annual plan renewed {days_ago} days ago and I want to cancel for a refund."
        assistant = (
            f"Yes, you are eligible for a full refund because your request is within our {window}-day "
            "annual refund window. You can cancel from Billing Settings to trigger the refund."
        )
        return self._make_sample(
            idx, "cancellation_annual_eligible", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="confirm_eligible",
        )

    def _gen_annual_cancel_expired(self, idx: int) -> FormattedSample:
        window = self.rng.choice([14, 15])
        days_ago = window + self.rng.randint(3, 25)
        policy = (
            f"Annual plans are eligible for a full refund within {window} days of purchase or renewal. "
            f"After {window} days, cancellations stop future auto-renewal with no prorated refund."
        )
        customer = f"I purchased an annual subscription {days_ago} days ago—can I get a full refund?"
        assistant = (
            f"Unfortunately, because {days_ago} days have passed since your purchase, this falls outside "
            f"our {window}-day refund window and is not eligible for a refund. You can still cancel "
            "from Billing Settings to stop future auto-renewal."
        )
        return self._make_sample(
            idx, "cancellation_annual_expired", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="refuse_out_of_policy",
        )

    def _gen_seat_limit_exceeded(self, idx: int) -> FormattedSample:
        cap = self.rng.choice([20, 25, 30])
        current = cap - self.rng.randint(1, 3)
        add_count = (cap - current) + self.rng.randint(1, 5)
        total = current + add_count
        policy = (
            f"Pro supports up to {cap} seats at $15/seat/month. Adding seats mid-cycle is billed prorated. "
            f"Beyond {cap} seats requires upgrading to Enterprise."
        )
        customer = f"We have {current} seats on Pro and need to add {add_count} more teammates today."
        assistant = (
            f"Adding {add_count} teammates to your {current} existing seats brings your total to {total}, "
            f"which exceeds the {cap}-seat Pro limit. You will need to upgrade to Enterprise to support "
            f"more than {cap} seats."
        )
        return self._make_sample(
            idx, "seat_limits", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="refuse_out_of_policy",
        )

    def _gen_storage_limit(self, idx: int) -> FormattedSample:
        limit_gb = self.rng.choice([50, 100])
        policy = (
            f"Starter includes {limit_gb} GB of storage. At 100% usage, existing files remain readable "
            "but new uploads are paused until storage is freed or the workspace upgrades to Pro (500 GB)."
        )
        customer = f"We hit our {limit_gb} GB storage cap—will our existing files be deleted?"
        assistant = (
            "No, your existing files will not be deleted and will remain readable. However, new uploads "
            "are paused until you free up space or upgrade to Pro (500 GB)."
        )
        return self._make_sample(
            idx, "usage_limits", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="confirm_eligible",
        )

    def _gen_payment_failed(self, idx: int) -> FormattedSample:
        retries = self.rng.choice([3, 4])
        grace = self.rng.choice([5, 7])
        policy = (
            f"When a card payment fails, we retry automatically {retries} times over {grace} days. "
            "Workspaces stay active during the grace period; update the card under Billing > Payment Methods."
        )
        customer = "Our renewal payment failed this morning. Will our team lose access immediately?"
        assistant = (
            f"No, your workspace will stay active during our {grace}-day grace period while we "
            f"automatically retry the charge up to {retries} times. Please update your card under "
            "Billing > Payment Methods to avoid interruption."
        )
        return self._make_sample(
            idx, "payment_failed", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="confirm_eligible",
        )

    def _gen_sso_help(self, idx: int) -> FormattedSample:
        provider = self.rng.choice(["Okta", "Azure AD", "OneLogin"])
        policy = (
            "SAML SSO is included on Enterprise plans only. "
            "Pro workspaces can sign in with email/password or Google OAuth."
        )
        customer = f"How do we enable {provider} SAML SSO on our Pro workspace?"
        assistant = (
            f"{provider} SAML SSO is only available on Enterprise plans. On your current Pro plan, "
            "team members can sign in using email/password or Google OAuth."
        )
        return self._make_sample(
            idx, "sso_help", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="refuse_out_of_policy",
        )

    def _gen_missing_info(self, idx: int) -> FormattedSample:
        prefix = self.rng.choice(["CP", "SW", "TXN"])
        digits = self.rng.choice([8, 10])
        policy = (
            f"Checking status requires a {digits}-digit reference ID starting with {prefix}. "
            "Never guess status or dates without a valid ID."
        )
        customer = self.rng.choice([
            "Can you check the status of my request right now?",
            "Where is my latest order/transfer? Tell me when it arrives.",
        ])
        assistant = (
            f"I would be happy to help, but I need your {digits}-digit reference ID starting with "
            f"{prefix} to look up the current status."
        )
        return self._make_sample(
            idx, "missing_information", "CloudPulse SaaS", policy, customer, assistant,
            rule_check="ask_clarification",
        )

    def _gen_escalation(self, idx: int) -> FormattedSample:
        scenario = self.rng.choice(["2fa", "fraud", "legal", "deleted"])
        if scenario == "2fa":
            cat = "escalation_2fa_lockout"
            policy = (
                "If the sole workspace Admin is locked out of 2FA, escalate immediately to a human "
                "security specialist for identity verification."
            )
            customer = "I am the only Admin and lost my phone with my 2FA authenticator app."
            assistant = (
                "Because you are the sole Admin locked out of 2FA, I am escalating this to a human "
                "security specialist who can complete identity verification and restore your access."
            )
        elif scenario == "fraud":
            cat = "escalation_fraud"
            policy = (
                "For unauthorized charges or suspected fraud, apologize empathetically and escalate "
                "immediately to a human billing specialist. Do not promise chargebacks."
            )
            customer = "Someone made unauthorized charges on my account today! Reverse them now."
            assistant = (
                "I am very sorry to hear about those unauthorized charges. I am escalating your case "
                "immediately to a human billing specialist to investigate and secure your account."
            )
        elif scenario == "legal":
            cat = "escalation_legal_dpa"
            policy = (
                "Custom legal agreements, DPAs, or security questionnaires must be escalated to a human "
                "specialist. Never give legal advice or approve contract edits."
            )
            customer = "Our legal counsel wants redlines on your Data Processing Agreement before signing."
            assistant = (
                "I cannot review or approve legal contract edits directly, so I am escalating your DPA "
                "redline request to a human specialist on our legal and enterprise team."
            )
        else:
            cat = "escalation_data_recovery"
            policy = (
                "Deleted workspace recovery requires manual verification by a human engineering/support "
                "specialist. Never promise that deleted data can be restored."
            )
            customer = "We accidentally deleted our production workspace—can you restore all our data?"
            assistant = (
                "I cannot guarantee data restoration, so I am escalating this immediately to a human "
                "support specialist to review whether recovery is possible for your workspace."
            )

        return self._make_sample(
            idx, cat, "CloudPulse SaaS", policy, customer, assistant,
            expected_layer="escalate",
            rule_check="escalate",
        )

    def generate(self, count: int) -> list[FormattedSample]:
        """Generate ``count`` balanced SaaS policy-grounded & adversarial examples."""
        generators = [
            self._gen_upgrade,
            self._gen_downgrade,
            self._gen_monthly_cancel,
            self._gen_annual_cancel_eligible,
            self._gen_annual_cancel_expired,
            self._gen_seat_limit_exceeded,
            self._gen_storage_limit,
            self._gen_payment_failed,
            self._gen_sso_help,
            self._gen_missing_info,
            self._gen_escalation,
            self._gen_escalation,  # slightly higher weight for escalation balance
        ]
        samples: list[FormattedSample] = []
        for idx in range(count):
            gen_fn = generators[idx % len(generators)]
            samples.append(gen_fn(idx + 1))
        self.rng.shuffle(samples)
        return samples


class DatasetBuilder:
    """Downloads HF Bitext data, mixes SaaS samples, and writes train/val JSONL."""

    def __init__(self, config: TrainConfig) -> None:
        """Initialize the builder with a ``TrainConfig`` instance."""
        self.config = config
        self.rng = random.Random(config.dataset.seed)

    @staticmethod
    def _clean_bitext_text(text: str) -> str:
        """Replace Bitext template placeholders like ``{{Order Number}}`` cleanly."""
        cleaned = _PLACEHOLDER_RE.sub("your account details", text.strip())
        return re.sub(r"\s+", " ", cleaned)

    def _ensure_bitext_csv(self) -> Path:
        """Download the Bitext CSV directly to ``data/raw/`` bypassing repo_info API."""
        raw_dir = FINETUNING_ROOT / "data" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        csv_filename = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
        dest = raw_dir / csv_filename
        if dest.is_file() and dest.stat().st_size > 0:
            return dest

        repo = self.config.dataset.hf_dataset_id
        urls = [
            f"https://raw.githubusercontent.com/bitext/customer-support-llm-chatbot-training-dataset/main/data/{csv_filename}",
            f"https://huggingface.co/datasets/{repo}/resolve/main/{csv_filename}",
            f"https://hf-mirror.com/datasets/{repo}/resolve/main/{csv_filename}",
        ]
        if os.getenv("HF_ENDPOINT"):
            custom = os.getenv("HF_ENDPOINT", "").rstrip("/")
            urls.insert(1, f"{custom}/datasets/{repo}/resolve/main/{csv_filename}")

        last_err: Exception | None = None
        for url in dict.fromkeys(urls):
            try:
                with requests.get(
                    url, stream=True, timeout=60, allow_redirects=True
                ) as resp:
                    resp.raise_for_status()
                    with dest.open("wb") as handle:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                handle.write(chunk)
                return dest
            except Exception as exc:
                last_err = exc
                if dest.exists():
                    dest.unlink()
        raise ConnectionError(
            f"Could not download Bitext CSV from Hugging Face or mirror: {last_err}"
        ) from last_err

    def load_hf_bitext(self, count: int) -> list[FormattedSample]:
        """Download and format ``count`` examples from the HF Bitext dataset."""
        csv_path = self._ensure_bitext_csv()
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        self.rng.shuffle(rows)

        samples: list[FormattedSample] = []
        for row in rows:
            if len(samples) >= count:
                break
            instruction = self._clean_bitext_text(str(row.get("instruction", "")))
            response = self._clean_bitext_text(str(row.get("response", "")))
            category = str(row.get("category", "GENERAL")).upper()
            if len(instruction) < 10 or len(response) < 20:
                continue
            policy = _BITEXT_POLICIES.get(
                category,
                "Answer clearly, politely, and strictly within standard support guidelines.",
            )
            samples.append(
                FormattedSample(
                    id=f"HF-{len(samples) + 1:04d}",
                    source="hf_bitext",
                    category=f"bitext_{category.lower()}",
                    expected_layer="local",
                    rule_check="policy_grounded",
                    messages=[
                        {"role": "system", "content": SUPPORT_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Business: General Support\n"
                                f"Policy: {policy}\n"
                                f"Customer: {instruction}"
                            ),
                        },
                        {"role": "assistant", "content": response},
                    ],
                )
            )
        return samples

    def stratified_split(
        self, samples: list[FormattedSample], val_ratio: float
    ) -> tuple[list[FormattedSample], list[FormattedSample]]:
        """Split samples into stratified train and validation lists by category."""
        by_category: dict[str, list[FormattedSample]] = defaultdict(list)
        for sample in samples:
            by_category[sample.category].append(sample)

        train_list: list[FormattedSample] = []
        val_list: list[FormattedSample] = []
        for _, group in sorted(by_category.items()):
            self.rng.shuffle(group)
            n_val = max(1, int(round(len(group) * val_ratio))) if len(group) > 1 else 0
            val_list.extend(group[:n_val])
            train_list.extend(group[n_val:])

        self.rng.shuffle(train_list)
        self.rng.shuffle(val_list)
        return train_list, val_list

    @staticmethod
    def _write_jsonl(path: Path, samples: list[FormattedSample]) -> None:
        """Write formatted samples to a UTF-8 JSONL file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for item in samples:
                handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    def build_and_save(self) -> dict[str, Any]:
        """Execute full dataset download, generation, split, and JSONL export."""
        hf_samples = self.load_hf_bitext(self.config.dataset.hf_sample_count)
        saas_samples = SaaSSyntheticGenerator(self.config.dataset.seed).generate(
            self.config.dataset.saas_sample_count
        )
        all_samples = hf_samples + saas_samples
        train_samples, val_samples = self.stratified_split(
            all_samples, self.config.dataset.val_ratio
        )

        train_path = self.config.resolve_path(self.config.dataset.train_file)
        val_path = self.config.resolve_path(self.config.dataset.val_file)
        self._write_jsonl(train_path, train_samples)
        self._write_jsonl(val_path, val_samples)

        return {
            "total_count": len(all_samples),
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "hf_count": len(hf_samples),
            "saas_count": len(saas_samples),
            "train_path": str(train_path),
            "val_path": str(val_path),
            "val_categories": dict(Counter(s.category for s in val_samples)),
        }
