"""An embedded reference can identify a different object from the enclosing image."""
import unittest

from scripts.inventory_receipt_fields import embedded_fields


class EmbeddedSourceTests(unittest.TestCase):
    def test_read_uid_of_enclosing_object_only(self):
        packet = b"""<data-set>
          <element tag="0008,0018">1.2.3</element>
          <sequence><item><element tag="0008,0018">1.2.4</element></item></sequence>
        </data-set>"""
        self.assertEqual(embedded_fields(packet), ("data-set", {"0008,0018": "1.2.3"}))
        self.assertEqual(embedded_fields(b"<metadata/>"), ("other_xml", {}))
