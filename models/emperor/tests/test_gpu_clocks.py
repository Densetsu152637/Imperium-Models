"""Training refuses a card with raised clocks, judging only the card that CUDA uses."""

import logging

import pytest

from emperor import gpu_clocks
from emperor.gpu_clocks import (
    CARD_REFUSED_EXIT_CODE,
    Card,
    CardRefused,
    check_clocks,
    pci_address,
    raise_above_stock,
    refusal,
)
from emperor.train import cli, sft
from emperor.train.config import ConfigError, TrainConfig, load_config

HERE, OTHER = (0, 1, 0), (0, 2, 0)


@pytest.fixture
def machine(monkeypatch):
    def set_cards(*cards, used=HERE):
        monkeypatch.setattr(gpu_clocks, "read_cards", lambda: list(cards))
        monkeypatch.setattr(gpu_clocks, "cuda_address", lambda: used)

    return set_cards


def test_a_raise_shows_in_the_offset_or_in_the_top_state():
    assert raise_above_stock(300, None, None) == 300
    assert raise_above_stock(0, 16001, 15001) == 1000  # a tuning tool: the offset stays 0
    assert raise_above_stock(None, 2900, 3000) == -100
    assert raise_above_stock(None, 2900, None) is None


def test_both_libraries_name_the_same_address():
    assert pci_address("00000000:0A:00.0") == pci_address("0000:0a:00.0") == (0, 10, 0)


def test_the_refusal_names_the_exact_settings():
    assert refusal(Card(HERE, 150, 0), 150, 0) is None
    text = refusal(Card(HERE, 151, 1000), 150, 0)
    assert "max_core_offset_mhz = 151 and max_memory_offset_mhz = 1000" in text
    assert "freeze the computer" in text
    assert "max_core" not in refusal(Card(HERE, 100, 1), 150, 0)


def test_only_the_card_that_cuda_uses_is_judged(machine, caplog):
    stock, raised = Card(HERE, 0, 0), Card(OTHER, 400, 1000)
    machine(raised, stock)
    check_clocks(TrainConfig())
    machine(raised, stock, used=OTHER)
    with pytest.raises(CardRefused, match="1000 MHz above stock"):
        check_clocks(TrainConfig())
    check_clocks(TrainConfig(max_core_offset_mhz=400, max_memory_offset_mhz=1000))
    machine(raised, used=HERE)
    with caplog.at_level(logging.WARNING):
        check_clocks(TrainConfig())
    assert "cannot be checked" in caplog.text


def test_fit_reads_the_clocks_at_every_start(tmp_path, monkeypatch, capsys, machine):
    trained = []
    monkeypatch.setattr(sft, "train", lambda *args: trained.append(1) or 0)
    config = tmp_path / "c.toml"
    config.write_text("", encoding="utf-8")
    machine(Card(HERE, 0, 1000))
    assert cli.main(["fit", "--config", str(config)]) == CARD_REFUSED_EXIT_CODE
    assert not trained and "max_memory_offset_mhz = 1000" in capsys.readouterr().err
    machine(Card(HERE, 0, 0))  # set back to stock between the runs
    assert cli.main(["fit", "--config", str(config)]) == 0 and trained == [1]


def test_a_negative_ceiling_is_a_config_error(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text("[train]\nmax_core_offset_mhz = -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be 0 or more"):
        load_config(config)
