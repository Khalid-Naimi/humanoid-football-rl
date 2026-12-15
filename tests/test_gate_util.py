"""A gate that crashes must say 'could not run' (exit 2), never 'failed' (exit 1)."""
import pytest

from humanoid_football.gate_util import exit_2_on_error


def test_crash_becomes_exit_code_2():
    def broken():
        raise ValueError("model file missing")
    with pytest.raises(SystemExit) as info:
        exit_2_on_error(broken)
    assert info.value.code == 2


def test_pass_and_fail_exit_codes_are_left_alone():
    for code in (0, 1):
        def gate(code=code):
            raise SystemExit(code)
        with pytest.raises(SystemExit) as info:
            exit_2_on_error(gate)
        assert info.value.code == code


def test_normal_return_is_untouched():
    assert exit_2_on_error(lambda: "fine") == "fine"
