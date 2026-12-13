"""Region lookup survives a busy time zone service (13/12/2026).

Measured on the api pod: timeapi.io answered 502 Bad Gateway in 4 of 20 lookups, which
showed "Could not look up the selected location." when an admin created a region.
The lookup now asks each service a second time after a 5xx or a connection error, and
falls back to Open-Meteo for the time zone. No real network is used here.
"""
import unittest
from unittest.mock import patch

import httpx

from backend.app.core.errors import ApplicationError
from backend.app.services import regions as region_service

GLASGOW = [{
    "lat": "55.861155", "lon": "-4.250169", "name": "Glasgow", "display_name": "Glasgow, Scotland, United Kingdom",
    "address": {"city": "Glasgow", "country_code": "gb"},
}]


def service(answers: dict[str, list]):
    """A transport that gives each host its next answer: (status, json) or an exception."""
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        answer = answers[host].pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return httpx.Response(status, json=body, request=request)

    return httpx.MockTransport(handle), calls


class LookupTests(unittest.TestCase):
    def lookup(self, answers: dict[str, list], query: str = "Glasgow"):
        transport, calls = service(answers)
        with patch.object(region_service, "_lookup_transport", return_value=transport), \
                patch.object(region_service, "_RETRY_PAUSE_SECONDS", 0):
            try:
                return region_service.lookup_region(query), calls
            finally:
                self.calls = calls

    def test_a_normal_lookup_uses_timeapi(self):
        result, calls = self.lookup({
            "nominatim.openstreetmap.org": [(200, GLASGOW)],
            "timeapi.io": [(200, {"timeZone": "Europe/London"})],
        })
        self.assertEqual(result["timezone"], "Europe/London")
        self.assertEqual(result["name"], "Glasgow")
        self.assertEqual(calls, ["nominatim.openstreetmap.org", "timeapi.io"])

    def test_one_bad_gateway_is_asked_again(self):
        result, calls = self.lookup({
            "nominatim.openstreetmap.org": [(503, {}), (200, GLASGOW)],
            "timeapi.io": [(502, {}), (200, {"timeZone": "Europe/London"})],
        })
        self.assertEqual(result["timezone"], "Europe/London")
        self.assertEqual(calls.count("timeapi.io"), 2)

    def test_open_meteo_gives_the_time_zone_when_timeapi_keeps_failing(self):
        result, calls = self.lookup({
            "nominatim.openstreetmap.org": [(200, GLASGOW)],
            "timeapi.io": [(502, {}), (502, {})],
            "api.open-meteo.com": [(200, {"timezone": "Europe/London"})],
        })
        self.assertEqual(result["timezone"], "Europe/London")
        self.assertEqual(calls[-1], "api.open-meteo.com")

    def test_a_timeout_moves_on_without_asking_the_same_service_again(self):
        result, calls = self.lookup({
            "nominatim.openstreetmap.org": [(200, GLASGOW)],
            "timeapi.io": [httpx.ReadTimeout("slow")],
            "api.open-meteo.com": [(200, {"timezone": "Europe/London"})],
        })
        self.assertEqual(result["timezone"], "Europe/London")
        self.assertEqual(calls.count("timeapi.io"), 1)

    def test_a_vietnamese_place_keeps_the_vietnam_time_zone(self):
        hanoi = [{**GLASGOW[0], "lat": "21.0283", "lon": "105.8542", "address": {"city": "Ha Noi", "country_code": "vn"}}]
        result, _calls = self.lookup({
            "nominatim.openstreetmap.org": [(200, hanoi)],
            "timeapi.io": [(502, {}), (502, {})],
            "api.open-meteo.com": [(200, {"timezone": "Asia/Bangkok"})],
        })
        self.assertEqual(result["timezone"], "Asia/Ho_Chi_Minh")

    def test_no_time_zone_anywhere_is_a_clear_error(self):
        with self.assertRaises(ApplicationError) as caught:
            self.lookup({
                "nominatim.openstreetmap.org": [(200, GLASGOW)],
                "timeapi.io": [(502, {}), (502, {})],
                "api.open-meteo.com": [(500, {}), httpx.ConnectError("down")],
            })
        self.assertEqual(caught.exception.code, "timezone_lookup_failed")
        self.assertEqual(caught.exception.status_code, 502)
        self.assertIn("try again", caught.exception.message.lower())

    def test_the_map_search_down_is_a_clear_error(self):
        with self.assertRaises(ApplicationError) as caught:
            self.lookup({"nominatim.openstreetmap.org": [(503, {}), (503, {})]})
        self.assertEqual(caught.exception.code, "region_lookup_failed")
        self.assertIn("try again", caught.exception.message.lower())
        self.assertEqual(self.calls.count("nominatim.openstreetmap.org"), 2)

    def test_an_unknown_place_is_not_asked_again(self):
        with self.assertRaises(ApplicationError) as caught:
            self.lookup({"nominatim.openstreetmap.org": [(200, [])]})
        self.assertEqual(caught.exception.code, "region_lookup_not_found")
        self.assertEqual(caught.exception.status_code, 404)

    def test_connections_stay_on_ipv4(self):
        transport = region_service._lookup_transport()
        self.assertEqual(transport._pool._local_address, "0.0.0.0")


if __name__ == "__main__":
    unittest.main()
