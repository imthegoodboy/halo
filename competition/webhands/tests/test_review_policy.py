import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eval"))
from webhands.review_policy import decide, reference_lines, title_mismatch


class VisibleReviewTests(unittest.TestCase):
    def test_multi_record_evidence_uses_page_order_and_refuses_ambiguity(self):
        goal="Tell me about AB-22 and AB-11."
        lines=["Office hours are posted", "Gate details for AB-11 begin here", "Gate details for AB-22 begin there"]
        self.assertEqual(reference_lines(goal,lines),lines[1:])
        self.assertEqual(reference_lines(goal,lines[:2]),[])
        self.assertEqual(reference_lines(goal,lines+[lines[-1]]),[])
        self.assertEqual(reference_lines(goal,["AB-22 not AB-11"]+lines),[])

    def test_truncated_review_title(self):
        self.assertTrue(title_mismatch("Use Autumn 54 as the title.","StaticText 'List name: 54'"))
        self.assertFalse(title_mismatch("Use Autumn 54 as the title.","StaticText 'List name: Autumn 54'"))
        self.assertTrue(title_mismatch('Create a list titled "Winter" and save it.',"StaticText 'List name: Spring'"))
    def review(self,goal,page,name,args,response,content=""):
        user=f"GOAL: {goal}\n\nHISTORY:\nempty\n\nPAGE:\n{page}"
        reply=dict(content=content,calls=[dict(name=name,arguments=json.dumps(args))] if name else [])
        def complete(req):
            self.assertIsNotNone(response,"Review should have stopped before calling the model")
            return dict(model="test",choices=[dict(message=dict(content=response),finish_reason="stop")])
        return decide(user,reply,5,"test",complete)

    def test_multi_fact_copy_preserves_order_and_supports_abstention(self):
        page="StaticText 'Gate 8 at noon'\nStaticText 'Gate 9 at four'"
        for answer, expected in (("[1,2]","Gate 8 at noon | Gate 9 at four"),("[2,1]","Both trips"),
                                 ("[1,3]","Both trips"),("[]","Both trips")):
            reply,_=self.review("Give both trips",page,"send_msg_to_user",{"text":"Both trips"},answer)
            self.assertEqual(json.loads(reply["calls"][0]["arguments"])["text"],expected)

    def test_wrong_order_returns_to_edit_for_tool_or_text_action(self):
        page="[1] link 'Edit selection'\n[2] button 'Confirm order'\nStaticText 'First item: Mug'\nStaticText 'Second item: Pen'"
        for name,text in (("click",""),(None,"click('2')")):
            reply,audit=self.review("Put Mug second and Pen first.",page,name,{"bid":"2"},None,text)
            self.assertTrue(audit["ordinal_conflict"])
            self.assertEqual(json.loads(reply["calls"][0]["arguments"]),{"bid":"1"})
        for answer,allowed in (("ALLOW",True),("STOP",False),("Maybe",False)):
            reply,_=self.review("Put Pen second and Mug first.",page,"click",{"bid":"2"},answer)
            self.assertEqual(json.loads(reply["calls"][0]["arguments"])["bid"],"2" if allowed else "1")
