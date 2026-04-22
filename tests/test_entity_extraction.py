"""Tests for entity extraction — validation and merge."""

import pytest
from app.llm.entity_extractor import EntityExtractor
from app.models.intents import ExtractedEntities
from app.models.state import CollectedData


class TestNameValidation:
    @pytest.mark.parametrize("valid_name", ["Alice", "Bob Smith", "José García"])
    def test_valid_names(self, valid_name):
        assert EntityExtractor._validate_name(valid_name) == valid_name

    @pytest.mark.parametrize("invalid_name", [
        None, "", " ", "a", "not", "none", "maybe", "hi", "ok",
        "hello", "12345", "user@email.com",
    ])
    def test_invalid_names(self, invalid_name):
        assert EntityExtractor._validate_name(invalid_name) is None


class TestEmailValidation:
    @pytest.mark.parametrize("valid_email", [
        "user@domain.com", "test.user@company.org", "a+b@c.co",
    ])
    def test_valid_emails(self, valid_email):
        assert EntityExtractor._validate_email(valid_email) == valid_email.lower()

    @pytest.mark.parametrize("invalid_email", [
        None, "", "not working", "user@", "@domain.com", "no-at-sign",
        "spaces in@email.com",
    ])
    def test_invalid_emails(self, invalid_email):
        assert EntityExtractor._validate_email(invalid_email) is None


class TestPlatformValidation:
    @pytest.mark.parametrize("input_val,expected", [
        ("YouTube", "youtube"), ("instagram", "instagram"),
        ("IG", "instagram"), ("fb", "facebook"),
        ("TikTok", "tiktok"), ("snap", "snapchat"),
        ("yt", "youtube"), ("Twitter/X", "twitter"),
    ])
    def test_valid_platforms_with_aliases(self, input_val, expected):
        assert EntityExtractor._validate_platform(input_val) == expected

    @pytest.mark.parametrize("invalid_platform", [
        None, "", "myspace", "pinterest", "whatsapp", "telegram",
    ])
    def test_invalid_platforms(self, invalid_platform):
        assert EntityExtractor._validate_platform(invalid_platform) is None


class TestMergeStrategy:
    def test_merge_fills_empty(self):
        existing = CollectedData()
        new = ExtractedEntities(name="Alice")
        merged = EntityExtractor.merge(existing, new)
        assert merged.name == "Alice"
        assert merged.email is None

    def test_merge_preserves_existing(self):
        existing = CollectedData(name="Alice", email="a@b.com")
        new = ExtractedEntities(name=None, email=None, platform="youtube")
        merged = EntityExtractor.merge(existing, new)
        assert merged.name == "Alice"
        assert merged.email == "a@b.com"
        assert merged.platform == "youtube"

    def test_merge_overwrites_with_new(self):
        existing = CollectedData(name="Alice")
        new = ExtractedEntities(name="Bob")
        merged = EntityExtractor.merge(existing, new)
        assert merged.name == "Bob"

    def test_merge_none_does_not_overwrite(self):
        existing = CollectedData(name="Alice", email="a@b.com")
        new = ExtractedEntities()
        merged = EntityExtractor.merge(existing, new)
        assert merged.name == "Alice"
        assert merged.email == "a@b.com"
