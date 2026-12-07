"""The chooser layout and the navigation, checked from the markup and stylesheet.

Layout is not rendered here (there is no browser in the test run), so these tests
pin what the markup and CSS promise: two cards, in order, each complete, in a grid
that is two columns wide and one column on a narrow screen, drawn only from the
existing design tokens.
"""

import re
from pathlib import Path

from django.test import Client, TestCase

from people.testing import make_user

CSS = (Path(__file__).resolve().parent.parent / "static" / "app.css").read_text(encoding="utf-8")


def block(selector):
    """The declarations of the first rule whose selector is exactly `selector`."""
    match = re.search(r"(?m)^%s\s*\{([^}]*)\}" % re.escape(selector), CSS)
    assert match, selector
    return match.group(1)


def people_css():
    start = CSS.index("/* Two cards side by side")
    end = CSS.index(".person-badge {")
    return CSS[start:end]


class ChooserMarkupTests(TestCase):
    def setUp(self):
        staff, _ = make_user("staff@example.com", staff=True)
        self.client = Client()
        self.client.force_login(staff)
        self.html = self.client.get("/").content.decode()

    def cards(self):
        return re.findall(r'<section class="person-card".*?</section>', self.html, re.S)

    def test_there_are_exactly_two_cards_anas_then_rahil(self):
        cards = self.cards()
        self.assertEqual(len(cards), 2)
        self.assertIn("Anas", cards[0])
        self.assertIn("Rahil", cards[1])

    def test_each_card_is_complete_so_rahils_is_not_a_stub(self):
        for card, name, device in zip(self.cards(), ("Anas", "Rahil"),
                                      ("Fitbit Air", "Fitbit Air")):
            self.assertIn(device, card)
            self.assertIn("Status", card)
            self.assertIn("Local date range", card)
            self.assertIn("Readings", card)
            self.assertIn("Open {}".format(name), card)

    def test_rahils_card_carries_the_honest_empty_state_and_no_numbers(self):
        rahil = self.cards()[1]
        self.assertIn("No data uploaded yet.", rahil)
        self.assertNotIn("Expected after the mid-project", rahil)
        self.assertNotIn("EmotiBit", rahil)
        self.assertNotRegex(re.sub(r'href="[^"]*"', "", rahil), r"\d{4}-\d{2}-\d{2}")

    def test_both_cards_sit_in_one_grid(self):
        self.assertEqual(self.html.count('<div class="people">'), 1)
        grid = self.html.split('<div class="people">')[1].split("</section>\n  </div>")[0]
        self.assertEqual(grid.count('class="person-card"'), 2)


class ChooserStyleTests(TestCase):
    def test_the_grid_is_two_columns_that_can_shrink(self):
        rule = block(".people")
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr))", rule)

    def test_it_stacks_on_a_narrow_screen(self):
        match = re.search(r"@media \(max-width: (\d+)px\)\s*\{\s*\.people\s*\{([^}]*)\}", CSS)
        self.assertIsNotNone(match)
        self.assertLessEqual(int(match.group(1)), 720)
        self.assertIn("grid-template-columns: minmax(0, 1fr)", match.group(2))

    def test_a_card_can_shrink_and_wraps_text_instead_of_being_cut_off(self):
        rule = block(".person-card")
        self.assertIn("min-width: 0", rule)
        self.assertIn("overflow-wrap: anywhere", rule)
        self.assertNotIn("overflow: hidden", rule)
        self.assertNotIn("nowrap", block(".device-chip"))

    def test_only_existing_design_tokens_are_used_no_new_colours(self):
        css = people_css()
        self.assertNotRegex(css, r"#[0-9a-fA-F]{3,8}\b")
        self.assertNotRegex(css, r"\b(rgb|rgba|hsl|hsla)\(")
        for token in set(re.findall(r"var\((--[\w-]+)\)", css)):
            self.assertRegex(CSS, r"(?m)^\s*%s\s*:" % re.escape(token), token)


class FullWidthTextTests(TestCase):
    def test_text_blocks_use_the_full_content_width(self):
        self.assertIn("main p, main li, main dd { max-width: none; }", CSS)
        self.assertNotIn("max-width: var(--measure)", CSS)

    def test_long_explanations_are_bullets_and_keep_their_caveats(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent / "templates" / "people"
        days = (root / "arousal.html").read_text(encoding="utf-8")
        for text in ("windows ({{ window_seconds }} s, stepping", "each already smoothed by the device",
                     "do not degrade gracefully", "its shares are not interpretable"):
            start = days.index(text)
            self.assertGreater(start, days.rindex("<li>", 0, start), text)
        sessions = (root / "sessions.html").read_text(encoding="utf-8")
        for text in ("They are subjective", "The body lags behind the label", "The same task stresses different people"):
            self.assertIn("<li>" + text, sessions)


class TopBarTests(TestCase):
    """One row from 1100px up (title, centred tabs, controls); tabs wrap to their own
    row below that; long labels are capped, never short ones."""

    def test_the_bar_is_a_three_column_grid_with_centred_tabs(self):
        rule = block("header.topbar")
        self.assertIn("display: grid", rule)
        self.assertIn("grid-template-columns: auto minmax(0, 1fr) auto", rule)
        self.assertIn("justify-self: center", block("header.topbar .tabs"))
        self.assertIn("white-space: nowrap", block(".topbar-end"))

    def test_below_1100px_the_tabs_take_their_own_row(self):
        match = re.search(r"@media \(max-width: 1100px\) \{(.*?)\n\}", CSS, re.S)
        self.assertIsNotNone(match)
        self.assertIn("header.topbar .tabs { grid-column: 1 / -1; grid-row: 2; }", match.group(1))

    def test_the_tight_range_caps_only_long_labels_and_keeps_tooltips(self):
        match = re.search(r"@media \(max-width: 1279px\) \{(.*?)\n\}", CSS, re.S)
        self.assertIsNotNone(match)
        self.assertIn("max-width: 12ch", match.group(1))
        self.assertIn("max-width: 18ch", match.group(1))
        self.assertGreater(18, len("Fitbit Air"))
        client = Client()
        client.force_login(make_user("bar@example.com", staff=True)[0])
        html = client.get("/p/anas/").content.decode()
        bar = re.search(r'<header class="topbar">.*?</header>', html, re.S).group(0)
        self.assertIn('<strong title="Anas">Anas</strong>', bar)
        self.assertIn('<span class="device-chip" title="Fitbit Air">Fitbit Air</span>', bar)
        self.assertIn('<span class="brand-name">Health Dashboard</span>', bar)


class TileStyleTests(TestCase):
    """One row of four tiles, two per row below 860px; numbers in --mono; the
    caution tile uses the notice's amber edge; existing tokens only."""

    def test_four_across_then_two_below_860px(self):
        self.assertIn("grid-template-columns: repeat(4, minmax(0, 1fr))", block(".tiles"))
        match = re.search(r"@media \(max-width: 860px\) \{\s*\.tiles \{([^}]*)\}", CSS)
        self.assertIsNotNone(match)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr))", match.group(1))

    def test_numbers_are_mono_words_are_not_and_caution_is_the_notice_style(self):
        self.assertIn("var(--mono)", block(".tile-value"))
        self.assertIn("var(--sans)", block(".tile-value.word"))
        self.assertIn("border-left: 3px solid var(--warn)", block(".tile.caution"))
        self.assertIn("border-left: 3px solid var(--warn)", block(".notice"))
        self.assertIn("text-transform: uppercase", block(".tile-label"))

    def test_only_existing_tokens(self):
        start = CSS.index("/* Tiles (Days and Sessions)")
        part = CSS[start:CSS.index("/* The timeline is drawn", start)]
        self.assertNotRegex(part, r"#[0-9a-fA-F]{3,8}\b|\b(rgb|rgba|hsl|hsla)\(|--accent")
        for token in set(re.findall(r"var\((--[\w-]+)\)", part)):
            self.assertRegex(CSS, r"(?m)^\s*%s\s*:" % re.escape(token), token)


class NavigationTests(TestCase):
    def test_import_data_is_in_the_person_navigation(self):
        staff, _ = make_user("staff@example.com", staff=True)
        client = Client()
        client.force_login(staff)
        for slug in ("anas", "rahil"):
            html = client.get("/p/{}/".format(slug)).content.decode()
            bar = re.search(r'<header class="topbar">.*?</header>', html, re.S).group(0)
            self.assertIn(">Import data<", bar)
            self.assertIn("/p/{}/import/".format(slug), bar)
            for tab in ("Overview", "Days", "Raw rows", "Sessions", "Model"):
                self.assertIn(">{}<".format(tab), bar)
