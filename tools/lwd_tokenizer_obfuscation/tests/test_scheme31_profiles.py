"""Independent restricted-group and complete Unicode-domain checks (S3 P01-P08)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_profiles import (
    generate_restricted_mapping,
    groups_for_policy,
    validate_restricted_mapping,
)

# These expectations do not import production group constants. A mistaken
# implementation group must not generate its own purported expected result.
JF_EXPECTED = (
    b"ghijkmopqvwxyz",
    b"GIJKLNOQRUVX",
    b"ABCF",
    b"!&=",
    b"()",
    b"<>",
    b"^`",
)
J0_EXPECTED = (
    b"ABCDF",
    b"!#$%&'()*;<=>?@GHIJKLMNOPQRSTUVWXYZ^_`ghijkmopqvwxyz|~",
)
UTF8_EXPECTED = (
    bytes(range(128, 144)),
    bytes(range(144, 160)),
    bytes(range(160, 192)),
    bytes(range(194, 224)),
    bytes(range(225, 237)) + bytes((238, 239)),
    bytes((241, 242, 243)),
)
CJK_EXPECTED = (
    bytes(range(128, 144)),
    bytes(range(144, 160)),
    bytes(range(160, 184)),
    bytes(range(184, 192)),
    bytes(range(194, 224)),
    bytes(range(229, 234)),
    bytes((225, 226, 227, 234, 235, 236, 238, 239)),
    bytes((241, 242, 243)),
)


def cycle(groups: tuple[bytes, ...], *, reverse: bool = False) -> BytePermutation:
    table = bytearray(range(256))
    for group in groups:
        targets = group[::-1] if reverse else group[1:] + group[:1]
        for original, mapped in zip(group, targets):
            table[original] = mapped
    return BytePermutation(bytes(table))


class RestrictedProfileTests(unittest.TestCase):
    def test_P01_P02_exact_independent_groups_and_counts(self) -> None:
        expected = {
            "jf_ascii": (JF_EXPECTED, 39),
            "j0_ascii": (J0_EXPECTED, 59),
            "jf_utf8": (JF_EXPECTED + UTF8_EXPECTED, 150),
            "j0_utf8": (J0_EXPECTED + UTF8_EXPECTED, 170),
            "jf_cjk": (JF_EXPECTED + CJK_EXPECTED, 149),
            "jf_cjk_leads": (JF_EXPECTED + (bytes(range(229, 234)),), 44),
        }
        self.assertEqual(sum(map(len, UTF8_EXPECTED)), 111)
        self.assertEqual(sum(map(len, CJK_EXPECTED)), 110)
        for policy, (groups, count) in expected.items():
            with self.subTest(policy=policy):
                self.assertEqual(groups_for_policy(policy), groups)
                self.assertEqual(sum(map(len, groups)), count)
                self.assertEqual(len(set(b"".join(groups))), count)
                permutation = cycle(groups)
                validate_restricted_mapping(permutation, policy)
                movable = set(b"".join(groups))
                self.assertTrue(
                    all(
                        permutation.table[b] == b
                        for b in range(256)
                        if b not in movable
                    )
                )

    def test_P03_all_bytes_and_all_ordered_pairs(self) -> None:
        pairs = bytes(
            value
            for left in range(256)
            for right in range(256)
            for value in (left, right)
        )
        for policy in (
            "jf_ascii",
            "j0_ascii",
            "jf_utf8",
            "j0_utf8",
            "jf_cjk",
            "jf_cjk_leads",
        ):
            for reverse in (False, True):
                with self.subTest(policy=policy, reverse=reverse):
                    permutation = cycle(groups_for_policy(policy), reverse=reverse)
                    mapped = permutation.apply(pairs)
                    self.assertEqual(mapped, bytes(permutation.table[b] for b in pairs))
                    self.assertEqual(permutation.restore(mapped), pairs)
                    self.assertEqual(
                        permutation.apply(pairs[:12345])
                        + permutation.apply(pairs[12345:]),
                        mapped,
                    )
                    self.assertEqual(sorted(permutation.table), list(range(256)))
                    self.assertEqual(len(mapped), len(pairs))
        validate_restricted_mapping(BytePermutation(bytes(range(256))), "jf_utf8")

    def test_P04_every_unicode_scalar_utf8_and_cjk_policy(self) -> None:
        for policy, groups in (
            ("jf_utf8", JF_EXPECTED + UTF8_EXPECTED),
            ("jf_cjk", JF_EXPECTED + CJK_EXPECTED),
        ):
            permutation = cycle(groups)
            count = 0
            for point in range(0x110000):
                if 0xD800 <= point <= 0xDFFF:
                    continue
                original = chr(point).encode("utf-8")
                mapped = permutation.apply(original)
                decoded = mapped.decode("utf-8", errors="strict")
                if (
                    len(decoded) != 1
                    or len(original) != len(mapped)
                    or permutation.restore(mapped) != original
                ):
                    self.fail(f"scalar invariant failed for {policy} at {point}")
                count += 1
            self.assertEqual(count, 1_112_064)

    def test_P05_complete_basic_cjk_changes_and_stays_in_range(self) -> None:
        permutation = cycle(JF_EXPECTED + CJK_EXPECTED)
        changed = 0
        for point in range(0x4E00, 0xA000):
            mapped = permutation.apply(chr(point).encode()).decode()
            self.assertTrue(0x4E00 <= ord(mapped) < 0xA000)
            changed += ord(mapped) != point
        self.assertEqual(changed, 20_992)

    def test_P06_only_E5_E9_changes_exactly_20480_scalars(self) -> None:
        permutation = cycle((bytes(range(0xE5, 0xEA)),))
        validate_restricted_mapping(permutation, "jf_cjk_leads")
        changed = fixed_basic = 0
        for point in range(0x110000):
            if 0xD800 <= point <= 0xDFFF:
                continue
            original = chr(point).encode()
            mapped = permutation.apply(original)
            if 0x5000 <= point < 0xA000:
                self.assertNotEqual(mapped, original)
                changed += 1
            elif mapped != original:
                self.fail(f"local-only permutation changed outside scalar {point}")
            if 0x4E00 <= point < 0x5000:
                fixed_basic += mapped == original
        self.assertEqual(changed, 20_480)
        self.assertEqual(fixed_basic, 512)

    def test_P07_fixed_and_cross_group_swaps_rejected(self) -> None:
        for left, right in (
            (ord("g"), ord("A")),
            (0xE0, 0xE1),
            (0xED, 0xEE),
            (0xF0, 0xF1),
            (0xF4, 0xF3),
            (0xC0, 0xC1),
            (10, 13),
            (0x8F, 0x90),
        ):
            table = bytearray(range(256))
            table[left], table[right] = table[right], table[left]
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                validate_restricted_mapping(BytePermutation(bytes(table)), "jf_utf8")
        with self.assertRaises(ValueError):
            validate_restricted_mapping(cycle(JF_EXPECTED + UTF8_EXPECTED), "jf_ascii")
        with self.assertRaises(ValueError):
            BytePermutation(b"a" * 256)
        for bad in ("unknown-private-payload", None, [], 1):
            with self.assertRaises(ValueError) as error:
                groups_for_policy(bad)
            self.assertNotIn("unknown-private-payload", str(error.exception))
        with self.assertRaises(TypeError):
            validate_restricted_mapping(bytes(range(256)), "jf_ascii")

    def test_P08_fixed_business_words_and_unicode_escape_are_visible(self) -> None:
        for groups in (JF_EXPECTED + UTF8_EXPECTED, J0_EXPECTED + UTF8_EXPECTED):
            permutation = cycle(groups)
            for value in (b"secret", b"data", b"result", b"\\u4e2d"):
                self.assertEqual(permutation.apply(value), value)
            self.assertNotEqual(permutation.apply("中文".encode()), "中文".encode())

    def test_os_random_draws_each_group_independently_and_allows_identity(self) -> None:
        expected = [
            bound
            for group in JF_EXPECTED + UTF8_EXPECTED
            for bound in range(len(group), 1, -1)
        ]
        with patch(
            "mixed_tokenizer.scheme31_profiles.secrets.randbelow",
            side_effect=lambda bound: bound - 1,
        ) as draw:
            identity = generate_restricted_mapping("jf_utf8")
        self.assertEqual(identity.table, bytes(range(256)))
        self.assertEqual([call.args[0] for call in draw.call_args_list], expected)
        for policy in (
            "jf_ascii",
            "j0_ascii",
            "jf_utf8",
            "j0_utf8",
            "jf_cjk",
            "jf_cjk_leads",
        ):
            validate_restricted_mapping(generate_restricted_mapping(policy), policy)


if __name__ == "__main__":
    unittest.main()
