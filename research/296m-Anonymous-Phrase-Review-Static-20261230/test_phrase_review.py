"""Synthetic-only anonymous integer clock regressions; no source or chart."""
import json
import random
import unittest
from phrase_review import review_phrase, Policy


def review(t, selected_ids=None, positive_ids=None, start=0, end=2000, **kwargs):
    sel=set(range(len(t)))if selected_ids is None else set(selected_ids)
    pos=set(range(len(t)))if positive_ids is None else set(positive_ids)
    return review_phrase(t,[i in sel for i in range(len(t))],
                         [i in pos for i in range(len(t))],start,end,**kwargs)


def matching(r,kind,part="flags"):
    return [f for f in r[part] if f["kind"]==kind]


class PhraseReview(unittest.TestCase):
    def test_supported_interior_gap_only_existing_unselected_id(self):
        t=[100,180,260,340,420]
        r=review(t,[0,1,3,4])
        a=matching(r,"interior_supported_candidate_gap")
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]["evidence"]["unselected_candidate_ids"],[2])
        self.assertEqual(a[0]["span_ms"],[180,341])
        self.assertEqual(a[0]["evidence"]["left_selected_candidate_id"],1)
        self.assertEqual(a[0]["evidence"]["right_selected_candidate_id"],3)
        self.assertTrue(r["no_added_deleted_or_moved_candidates"])

    def test_no_grid_extrapolation_or_unsupported_middle(self):
        self.assertFalse(matching(review([100,180,340,420]),"interior_supported_candidate_gap"))
        r=review([100,180,260,340,420],[0,1,3,4],[0,1,3,4])
        self.assertFalse(matching(r,"interior_supported_candidate_gap"))
        r=review([100,180,260,340,420],[1,2,3])
        self.assertFalse(matching(r,"interior_supported_candidate_gap"))

    def test_chain_break_at_cut_close_ambiguity_and_long_gap(self):
        t=[100,180,260,340,420]
        self.assertFalse(matching(review(t,[0,1,3,4],cuts_ms=[250]),"interior_supported_candidate_gap"))
        self.assertFalse(matching(review([100,180,185,260,340,420],[0,1,3,4,5]),"interior_supported_candidate_gap"))
        self.assertFalse(matching(review([100,180,260,700,780],[0,1,3,4]),"interior_supported_candidate_gap"))

    def test_multiple_interior_observed_holes_not_grid_fill(self):
        t=list(range(100,900,80))
        r=review(t,[0,1,4,5,7,8,9])
        a=matching(r,"interior_supported_candidate_gap")
        self.assertEqual([f["evidence"]["unselected_candidate_ids"]for f in a],[[2,3],[6]])
        self.assertTrue(all(f["review_only"]and f["no_edit"]for f in a))

    def test_protected_context_not_hard_failure(self):
        t=[100,180,260,340,420]
        r=review(t,[0,1,3,4],protected_spans=[(260,261)])
        self.assertFalse(matching(r,"interior_supported_candidate_gap"))
        a=matching(r,"interior_supported_candidate_gap","context_only")
        self.assertEqual(a[0]["context_reason"],"caller_protected_span")
        # Right edge excluded: [100,180) does NOT overlap [180,341).
        r=review(t,[0,1,3,4],protected_spans=[(100,180)])
        self.assertEqual(len(matching(r,"interior_supported_candidate_gap")),1)

    def test_isolated_supported_accent_not_risk_unconfirmed_has_context(self):
        t=[1400,1800,2100,3000,3900,4200,4600]
        r=review(t,end=6000)
        self.assertFalse(matching(r,"unconfirmed_isolated_selected_row"))
        a=matching(r,"isolated_selected_row","context_only")
        self.assertTrue(any(x["evidence"]["candidate_id"]==3 and
                            x["context_reason"]=="positive_supported_accent"for x in a))
        r=review(t,positive_ids=[0,1,2,4,5,6],end=6000)
        a=matching(r,"unconfirmed_isolated_selected_row")
        self.assertEqual([x["evidence"]["candidate_id"]for x in a],[3])
        self.assertEqual(a[0]["evidence"]["positive_support"],False)

    def test_isolated_unknown_abstains_if_context_missing_or_boundary(self):
        t=[1400,1800,2100,3000,3900,4200,4600]
        self.assertFalse(matching(review(t,positive_ids=[],end=6000),"unconfirmed_isolated_selected_row"))
        self.assertFalse(matching(review(t,positive_ids=[0,1,2,4,5,6],end=6000,cuts_ms=[2500]),"unconfirmed_isolated_selected_row"))
        self.assertFalse(matching(review([150,1000,1850],positive_ids=[0,2]),"unconfirmed_isolated_selected_row"))
        r=review(t,positive_ids=[0,1,2,4,5,6],end=6000,protected_spans=[(3000,3001)])
        self.assertFalse(matching(r,"unconfirmed_isolated_selected_row"))
        self.assertEqual(matching(r,"unconfirmed_isolated_selected_row","context_only")[0]["context_reason"],"caller_protected_span")

    def test_density_change_at_equal_windows_only_coverage_step(self):
        t=list(range(100,1000,100))+list(range(1100,2000,100))
        r=review(t,selected_ids=range(9))
        a=matching(r,"row_density_coverage_step")
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]["evidence"]["positive_candidates"],[9,9])
        self.assertEqual(a[0]["evidence"]["covered_positive_fractions"],[[9,9],[0,9]])
        self.assertEqual(a[0]["evidence"]["direction"],"decrease")
        r=review(t,selected_ids=range(9,18))
        self.assertEqual(matching(r,"row_density_coverage_step")[0]["evidence"]["direction"],"increase")
        self.assertFalse(matching(review(t,selected_ids=range(9),cuts_ms=[1000]),"row_density_coverage_step"))
        self.assertFalse(matching(review(t,selected_ids=range(9),protected_spans=[(990,1010)]),"row_density_coverage_step"))

    def test_supported_high_speed_and_recovery_are_not_anomalies(self):
        # Same positive evidence and selection on a rapid burst followed by rest.
        t=list(range(100,300,25))+list(range(1000,1900,50))
        r=review(t)
        self.assertFalse(r["flags"])
        t=list(range(1000,1900,40))
        r=review(t)
        self.assertFalse(r["flags"])
        self.assertEqual(matching(r,"row_density_transition","context_only")[0]["context_reason"],
                         "insufficient_observed_support")
        t=[100,300,500,700]+list(range(1000,1900,50))
        r=review(t)
        self.assertFalse(r["flags"])
        self.assertEqual(matching(r,"row_density_transition","context_only")[0]["context_reason"],
                         "support_changes_or_coverage_step_not_established")

    def test_exact_half_open_clock_and_translation(self):
        t=[0,200,400,800,1000,1200,1400,1600]
        original=review(t,selected_ids=range(4,8))
        a=matching(original,"row_density_coverage_step")
        self.assertEqual(a[0]["evidence"]["positive_candidates"],[4,4])
        shifted=review([x+12345 for x in t],selected_ids=range(4,8),start=12345,end=14345)
        b=matching(shifted,"row_density_coverage_step")
        self.assertEqual(b[0]["span_ms"],[x+12345 for x in a[0]["span_ms"]])
        for k in ("selected_rows","positive_candidates","covered_positive_fractions"):
            self.assertEqual(a[0]["evidence"][k],b[0]["evidence"][k])

    def test_no_evidence_and_empty_pool_is_not_false_negative_truth(self):
        self.assertFalse(review([],end=5000)["flags"])
        x=[100,200,300,400,500,1100,1200,1300]
        r=review(x,range(5),[],end=2000)
        self.assertFalse(r["flags"])
        self.assertEqual(r["unconfirmed_selected_rows"],5)
        self.assertIn("UNKNOWN",r["limitations"][0])
        json.dumps(r,allow_nan=False)

    def test_invalid_clock_mask_sections_resources(self):
        for t,s,p,lo,hi,kw in [
            ([0,0],[True,True],[True,True],0,10,{}),
            ([1.5],[True],[True],0,10,{}),
            ([10],[True],[True],0,10,{}),
            ([1],[1],[True],0,10,{}),
            ([1],[True],[False,True],0,10,{}),
            ([1],[True],[True],0,10,dict(cuts_ms=[9,4])),
            ([1],[True],[True],0,10,dict(protected_spans=[(1,5),(4,7)])),
            ([1],[True],[True],0,2000,dict(policy=Policy(max_review_boundaries=1,density_window_ms=100,density_step_ms=100))),
        ]:
            with self.assertRaises(ValueError):
                review_phrase(t,s,p,lo,hi,**kw)

    def test_300_random_geometry_diagnostics_never_edit_or_reconstruct(self):
        rng=random.Random(315)
        for _ in range(300):
            t=[];cur=0
            for k in range(rng.randrange(1,100)):
                cur+=rng.randint(10,220);t.append(cur)
            selected=tuple(rng.random()<.7 for _ in t)
            pos=tuple(rng.random()<.85 for _ in t)
            before=(tuple(t),selected,pos)
            end=cur+1000
            r=review_phrase(t,selected,pos,0,end)
            self.assertEqual(before,(tuple(t),selected,pos))
            self.assertEqual(r["original_selected_rows"],sum(selected))
            self.assertTrue(r["no_added_deleted_or_moved_candidates"])
            for f in r["flags"]:
                a,b=f["span_ms"];self.assertTrue(0<=a<b<=end)
                self.assertTrue(f["no_edit"]and f["review_only"])
                ev=f["evidence"]
                if f["kind"]=="interior_supported_candidate_gap":
                    ids=ev["unselected_candidate_ids"]
                    self.assertTrue(all(pos[i]and not selected[i]for i in ids))
                    i,j=ev["left_selected_candidate_id"],ev["right_selected_candidate_id"]
                    self.assertTrue(selected[i]and selected[j]and pos[i]and pos[j])
                    self.assertEqual(ids,list(range(i+1,j)))
                elif f["kind"]=="unconfirmed_isolated_selected_row":
                    i=ev["candidate_id"]
                    self.assertTrue(selected[i]and not pos[i])
                elif f["kind"]=="row_density_coverage_step":
                    q=ev["boundary_ms"];w=1000
                    expected=[[]for _ in range(2)]
                    for l,(lo,hi) in enumerate([(q-w,q),(q,q+w)]):
                        expected[l]=[sum(lo<=z<hi and mask[i]for i,z in enumerate(t))for mask in (selected,pos,tuple(x and y for x,y in zip(selected,pos)))]
                    self.assertEqual(ev["selected_rows"],[x[0]for x in expected])
                    self.assertEqual(ev["positive_candidates"],[x[1]for x in expected])
                    self.assertEqual(ev["selected_positive_candidates"],[x[2]for x in expected])
                else:self.fail("unknown flag")
            # Complete positive evidence+selection cannot be flagged for merely
            # rapid density, local pressure or sparse isolated accents.
            self.assertFalse(review_phrase(t,[True]*len(t),[True]*len(t),0,end)["flags"])


if __name__=="__main__":
    unittest.main(verbosity=2)
