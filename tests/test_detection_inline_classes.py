"""Exercise accepting just the selected suggestion with a class chosen on the canvas."""

from copy import deepcopy
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from engine.services import dataset_autolabel_detection_service as engine


class InlineSuggestionClassTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = engine.DatasetAutoLabelDetectionService()
        self.first_box = dict(
            class_id=3, class_name="unmapped", dataset_class_id=None,
            has_dataset_class=False, x=.1, y=.2, w=.3, h=.4, confidence=.8,
        )
        self.second_box = dict(
            class_id=8, class_name="player", dataset_class_id=97,
            has_dataset_class=True, x=.6, y=.5, w=.3, h=.2, confidence=.9,
        )
        self.item = dict(
            status="pending", updated_at="v1", boxes=[self.first_box, self.second_box]
        )
        self.manifest = {"detection": {"by_model": {"nano": {"one": self.item}}}}
        self.saved = dict(class_id=0, x=.8, y=.2, w=.1, h=.2)
        self.dataset = dict(
            classes=[{"id": 0, "name": "player"}, {"id": 1, "name": "referee"}],
            images=[dict(id="one", boxes=[self.saved], detection_done=False)],
        )

    async def apply_box(self, **kwargs):
        with (
            patch.object(self.service, "_load_manifest", AsyncMock(return_value=self.manifest)),
            patch.object(self.service, "_save_manifest", AsyncMock()),
            patch.object(engine.dataset_service, "get_dataset", return_value=self.dataset),
            patch.object(engine.dataset_service, "update_image_boxes") as update,
        ):
            try:
                result = await self.service.apply_detection_suggestions("test", "nano", ["one"], **kwargs)
            finally:
                self.update_calls = update.call_args_list
            return result

    async def test_override_preserves_geometry_and_other_pending_suggestions(self):
        result = await self.apply_box(
            action="accept", box_index=0, override_class_id=1, expected_suggestion_updated_at="v1"
        )
        self.assertEqual(result["boxes_accepted"], 1)
        expected = dict(class_id=1, x=.1, y=.2, w=.3, h=.4)
        self.assertEqual(self.update_calls[0].args, ("test", "one", [self.saved, expected]))
        self.assertEqual(self.item["status"], "pending")
        self.assertEqual(len(self.item["boxes"]), 1)
        self.assertEqual(self.item["boxes"][0]["class_name"], "player")

    async def test_default_accept_remaps_an_outdated_cached_class_id(self):
        await self.apply_box(action="accept", box_index=1)
        self.assertEqual(self.update_calls[0].args[2][-1]["class_id"], 0)

    async def test_stale_or_invalid_override_does_not_touch_boxes(self):
        for options in (
            dict(box_index=0, override_class_id=3),
            dict(box_index=0, override_class_id=1, expected_suggestion_updated_at="older"),
            dict(override_class_id=1),
        ):
            before = deepcopy(self.manifest)
            with self.assertRaises(ValueError):
                await self.apply_box(action="accept", **options)
            self.assertEqual(self.update_calls, [])
            self.assertEqual(self.manifest, before)
