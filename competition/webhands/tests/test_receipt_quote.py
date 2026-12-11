import json
import unittest
from unittest.mock import Mock

from webhands.receipt_quote import quote_reply


class ReceiptQuoteTests(unittest.TestCase):
    user = ("GOAL: Confirm my ticket\n\nHISTORY:\nStaticText 'Old ticket'\n\nPAGE:\n"
            "URL: https://help.example/receipt\n[7] button 'Cancel'\nStaticText 'Ticket received'")
    reply = {"calls": [{"name": "send_msg_to_user", "arguments": '{"text":"Your ticket was received."}'}]}

    @staticmethod
    def response(text, finish="stop"):
        return {"model":"local","choices":[{"message":{"content":text}, "finish_reason":finish}]}

    def test_uses_only_current_visible_line_and_keeps_proposal(self):
        complete = Mock(return_value=self.response("1"))
        answer, evidence = quote_reply(self.user, self.reply, 7, "local", complete)
        self.assertEqual(json.loads(answer["calls"][0]["arguments"]), {"text":"Ticket received"})
        self.assertEqual(evidence["proposal"], self.reply["calls"][0])
        request = complete.call_args.args[0]
        self.assertEqual(json.loads(request["messages"][1]["content"])["visible_lines"], {"1":"Ticket received"})
        self.assertNotIn("tools", request)

    def test_keeps_reply_for_abstention_invalid_or_truncated_selection(self):
        for value, reason in (("0","stop"),("2","stop"),("1 plus 2","stop"),("1","length")):
            with self.subTest(value=value, reason=reason):
                result, _ = quote_reply(self.user, self.reply, 7, "local",lambda req:self.response(value,reason))
                self.assertIs(result, self.reply)

    def test_ignores_actions_and_existing_quotes(self):
        for calls in ([], [{"name":"click","arguments":'{"bid":"7"}'}],
                      self.reply["calls"]*2, [{"name":"send_msg_to_user","arguments":'{"text":"Ticket received"}'}]):
            complete = Mock()
            before = {"calls": calls}
            after, evidence = quote_reply(self.user,before,7,"local",complete)
            self.assertIs(after,before)
            self.assertIsNone(evidence)
            complete.assert_not_called()
