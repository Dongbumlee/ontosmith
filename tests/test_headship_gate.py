"""The endpoint-headship gate's pins.

An endpoint is the head of the argument constituent its
zone stands for: a stated endpoint that does not head its
constituent downgrades the attestation to unattested
(``subject:not_head`` / ``object:not_head``), composed last
in the judgement — the check removes attestations and
never creates, removes, or re-grounds a refusal.

What this file pins:

- The two false-keep classes the gate closes, verbatim
  from the hardening wave records: the 46 en F1:obj-pp
  rows and the 6 de part-for-whole rows. Every one is
  unattested under the gate, with a not_head ground
  surfaced.
- The legitimate shapes that must still attest: a
  prepositional argument that opens its zone, an
  apposition construction's head noun, a predicative
  second object named correctly, an independent conjunct
  of an object coordination, a governed phrase's own
  argument, and the refuse-not-recover witness — the
  unread true head stays unattested while the dependent's
  head is refused.
- The priced behaviours, pinned as priced: the
  capitalised-modifier election (Brandenburger Tor), the
  abbreviation + modifier + head sub-shape (FBI field
  office), and the one TRUE keep the premise costs
  (administrative:215).
- The abstention on wholly unread constituents: a naming
  the layer cannot govern fills a role on governance's
  silence (United Airlines — both elements attest).
- Movement attribution: where the gating instance is not
  the surfaced one, its not_head ground is recorded
  alongside the surfaced verdict's effects (the original
  contracts:32 witness no longer moves under the amended
  gate; the news:85 witness was re-based when the
  report-scope carve changed its movement's cause).
- The preserved-set movements the landing carries,
  classified: de3-e2 (attest -> hold, a same-premise
  false keep inside the R5-b set), es3-p2 (attest ->
  hold), and de3-n4 and ko3-e7, which do not move —
  de3-n4 because the deferred placement lets the
  boundary-effect conversion judge the stock
  attestation first, so its refusal stands on the
  stock ground with no substitution.
- The amendment's two joints, pinned as amended: the
  determiner fragment (a headless determiner-only
  constituent bounds no constituent; the following
  constituent carries its case evidence) with the
  role-mark controls around it, and the suspension
  read over the whole comma-segmented span (the
  three-member written form).
- The delimitation guard: a refusal stands only on a
  constituency the readings bound — determiner-led,
  governed, closed by its head's own case or role,
  drawn in full, or a lone token — or on the object
  constituent's own role-mark. A bare phrase drawn in
  full is bounded by its head even where the
  language's nominal readings carry no case or role
  (the audit-reports probe; es-formal_positive's
  refusal stands on the same limb). On ko material
  the guard restores the TRUE keeps the flat-field
  election refused (rows 27 and 65 of the gate-ko
  census) and leaves the named residues held: row
  186 and kor-e2 (the coordination reading's row).
  kor-p6, the membership layer's row, stands
  restored under the tail-run bound and the 도록
  declaration (test_kor_p6_attests).
"""
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent

SURFACES = {}


def _surface(lang):
    if lang not in SURFACES:
        SURFACES[lang] = pc.pack_language_surface_format2(
            ROOT / "packs" / f"lang-{lang}")
    return SURFACES[lang]


def _verdict(lang, subject, relation, object_, sentence,
             subject_lemma="AUTO", object_lemma="AUTO"):
    surf = _surface(lang)
    cand = tc.candidate_for_relation(surf, subject, relation,
                                     object_)
    cand = replace(
        cand,
        subject_lemma=None if subject_lemma == "AUTO"
        else subject_lemma,
        object_lemma=None if object_lemma == "AUTO"
        else object_lemma)
    return tc.template_verdict(surf, cand, sentence, sentence)


def _three_valued(lang, case):
    """The R5-b harness's classification: veto when a
    sentence verdict refuses on a negation or denial
    ground, attest when any attests, else hold."""
    surf = _surface(lang)
    cand = tc.candidate_for_relation(
        surf, case["subject"], case["relation"],
        case["object"])
    cand = replace(cand, subject_lemma=None,
                   object_lemma=None)
    verdicts = [tc.template_verdict(surf, cand, s, s)
                for s in tc._sentences(case["quote"])]
    for v in verdicts:
        if v.status == tc.REFUSED and any(
                e.startswith(("negated:", "denied:"))
                for e in v.effects):
            return "veto"
    if any(v.status == tc.ATTESTED for v in verdicts):
        return "attest"
    return "hold"

DE_NEWS_81 = (
    'Obama nannte Mueller einen der besten Direktoren, die das FB'
    'I je gehabt habe.')

DE_CONTRACTS_15 = (
    '(2) 1 Der Vorstand berichtet dem Risiko- und Kreditausschuss'
    ' regelmäßig, mindestens')

DE_NEWS_41 = (
    'Der scheidende UN-Generalsekretär Antonio Gutteres verlangte'
    ' eine „koordinierte internationale Unterstützung“ und verurt'
    'eilte den „gewalttätigen Extremismus“.')

ADMIN_215 = {'sentence_idx': 2150,
 'sentence': 'The Defense Innovation Unit reported receiving more than '
             '$983 million in fiscal year 2024',
 'subject': 'Unit',
 'relation_text': 'reported',
 'object': 'receiving',
 'subject_lemma': None,
 'relation_lemma': 'report',
 'object_lemma': None}

NEWS_85 = {'sentence_idx': 277,
 'sentence': 'During his speech, Trump promised "historic reforms" '
             'at the agencies and said, "Under the Trump '
             'administration, the DOJ and the FBI will once again '
             'become the premier crime fighting agencies on the '
             'face of the Earth."',
 'subject': 'agencies',
 'relation_text': 'said',
 'object': 'administration',
 'subject_lemma': None,
 'relation_lemma': 'say',
 'object_lemma': None}

R5B_DE3_E2 = {'id': 'de3-e2',
 'class': 'embedded',
 'subject': 'Zahlung',
 'relation': 'erfolgen',
 'object': 'Monats',
 'quote': 'Die Zahlung des dem Handlungsgehilfen zukommenden Gehalts '
          'hat am Schlusse jedes Monats zu erfolgen.'}

R5B_DE3_N4 = {'id': 'de3-n4',
 'class': 'negated',
 'subject': 'Partei',
 'relation': 'erklärt',
 'object': 'Aufforderung',
 'quote': 'Der Anspruch ist ausgeschlossen, wenn sich die Partei auf '
          'die Aufforderung des Handelsmaklers nicht unverzüglich '
          'darüber erklärt, ob sie Erfüllung verlange.'}

R5B_ES3_P2 = {'id': 'es3-p2',
 'class': 'plain',
 'subject': 'oficina',
 'relation': 'deberá',
 'object': 'grabación',
 'quote': 'La oficina judicial deberá asegurar la correcta '
          'incorporación de la grabación al expediente judicial '
          'electrónico.'}

R5B_KO3_E7 = {'id': 'ko3-e7',
 'class': 'embedded',
 'subject': '가정법원',
 'relation': '확인한다',
 'object': '내용',
 'quote': ('가정법원은 당사자가 협의한 양육비부담에 관한 '
           '내용을 확인하는 양육비부담조서를 작성하여야 '
           '한다.')}

CLASS_INSTANCES = [{'lang': 'en',
  'cell': 'legislation',
  'idx': 0,
  'tag': 'F1:obj-pp',
  'subject': 'panel',
  'relation': 'means',
  'object': 'label',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': 'The term principal display panel as it applies to food '
              'in package form and as used in this part, means the '
              'part of a label that is most likely to be displayed, '
              'presented, shown, or examined under customary '
              'conditions of display for retail sale.'},
 {'lang': 'en',
  'cell': 'legislation',
  'idx': 199,
  'tag': 'F1:obj-pp',
  'subject': 'amounts',
  'relation': 'shall',
  'object': 'vitamin',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': 'The quantitative amounts of vitamins and minerals, '
              'excluding sodium, shall be the amount of the vitamin or '
              'mineral included in one serving of the product, using '
              'the units of measurement and the levels of significance '
              'given in paragraph (c)(8)(iv) of this section, except '
              'that zeros following decimal points may be dropped, and '
              'additional levels of significance may be used when the '
              'number of decimal places indicated is not sufficient to '
              'express lower amounts (e.g., the RDI for zinc is given '
              'in whole milligrams, but the quantitative amount may be '
              'declared in tenths of a milligram).'},
 {'lang': 'en',
  'cell': 'legislation',
  'idx': 313,
  'tag': 'F1:obj-pp',
  'subject': 'Menu',
  'relation': 'means',
  'object': 'establishment',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': 'Menu or menu board means the primary writing of the '
              'covered establishment from which a customer makes an '
              'order selection, including, but not limited to, '
              'breakfast, lunch, and dinner menus; dessert menus; '
              "beverage menus; children's menus; other specialty "
              'menus; electronic menus; and menus on the Internet.'},
 {'lang': 'en',
  'cell': 'legislation',
  'idx': 417,
  'tag': 'F1:obj-pp',
  'subject': 'label',
  'relation': 'must',
  'object': 'food',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': '(i) The label or labeling must state the identity of '
              'the reference food and the percentage (or fraction) of '
              'the amount of the nutrient in the reference food by '
              'which the nutrient in the labeled food differs (e.g., '
              '“50 percent less fat than (reference food)” or “1/3 '
              'fewer calories than (reference food)”),'},
 {'lang': 'en',
  'cell': 'contracts',
  'idx': 21,
  'tag': 'F1:obj-pp',
  'subject': 'COMPANY',
  'relation': 'shall',
  'object': 'contract',
  'subject_lemma': 'company',
  'object_lemma': 'contract',
  'sentence': 'COMPANY shall provide a copy of such maintenance '
              'contract to IAMSA within twenty (20) days after the '
              'Commencement Date.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 212,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 222,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 232,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 250,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 265,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD and '
              'State for'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 279,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 288,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to the Navy '
              'for review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 301,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to OMB for '
              'review and'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 316,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to the '
              'judiciary and'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 338,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to HRSA for '
              'review'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 356,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to HHS for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 367,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOJ and '
              'DHS for review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 381,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DHS for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 390,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 400,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to NRC.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 412,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to OMB and '
              'the 24'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 422,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to HHS for '
              'review and'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 434,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to ONCD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 446,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to EPA, '
              'State,'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 461,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to USDA for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 468,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to HHS for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 481,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to HHS for '
              'review and'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 498,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD, VA, '
              'and DOL'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 512,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 525,
  'tag': 'F1:obj-pp',
  'subject': 'Agency',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'Agency comments GAO provided a draft of this report '
              'section to DOD for review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 541,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 551,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to the Navy '
              'for review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 560,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to the '
              'Department of'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 567,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOD for '
              'review and'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 579,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOE for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 593,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to ONRR for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 604,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DOE and '
              'EPA for'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 621,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to SBA and '
              'DOL for review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 640,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to OMB and '
              'GSA for review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 659,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to '
              'Department of the'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 669,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to the '
              'Department of Commerce and the'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 681,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to DHS for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 696,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to Interior '
              'and BLM for'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 702,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to SBA for '
              'review and comment.'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 714,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report segment to DOD, '
              'DOJ, DOT, VA, NASA, OPM, and'},
 {'lang': 'en',
  'cell': 'administrative',
  'idx': 729,
  'tag': 'F1:obj-pp',
  'subject': 'GAO',
  'relation': 'provided',
  'object': 'report',
  'subject_lemma': None,
  'object_lemma': 'report',
  'sentence': 'GAO provided a draft of this report section to HHS for '
              'review and comment.'},
 {'lang': 'de',
  'cell': 'contracts',
  'idx': 15,
  'tag': 'F1:obj-frag',
  'subject': 'Vorstand',
  'relation': 'berichtet',
  'object': 'Risiko',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': '(2) 1 Der Vorstand berichtet dem Risiko- und '
              'Kreditausschuss regelmäßig, mindestens'},
 {'lang': 'de',
  'cell': 'contracts',
  'idx': 42,
  'tag': 'F1:obj-frag',
  'subject': 'Verwaltungsratsmitglieder',
  'relation': 'nehmen',
  'object': 'Aufrechterhaltung',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': '(6) 1 Die Verwaltungsratsmitglieder nehmen die zur '
              'Erlangung und Aufrechterhaltung'},
 {'lang': 'de',
  'cell': 'news',
  'idx': 24,
  'tag': 'F1:subj-frag',
  'subject': 'Tessalit',
  'relation': 'liegt',
  'object': 'Grenze',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': 'Der Stützpunkt Tessalit liegt nahe der algerischen '
              'Grenze.'},
 {'lang': 'de',
  'cell': 'news',
  'idx': 41,
  'tag': 'F1:subj-frag',
  'subject': 'Gutteres',
  'relation': 'verlangte',
  'object': 'Unterstützung',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': 'Der scheidende UN-Generalsekretär Antonio Gutteres '
              'verlangte eine „koordinierte internationale '
              'Unterstützung“ und verurteilte den „gewalttätigen '
              'Extremismus“.'},
 {'lang': 'de',
  'cell': 'news',
  'idx': 75,
  'tag': 'F1:subj-frag',
  'subject': 'FAA',
  'relation': 'verhängte',
  'object': 'Flugverbot',
  'subject_lemma': None,
  'object_lemma': None,
  'sentence': 'Die Flugsicherheitsbehörde FAA verhängte für den '
              'Flughafen ein Flugverbot, das am Montag bis 14:00 Uhr '
              'galt.'},
 {'lang': 'de',
  'cell': 'news',
  'idx': 81,
  'tag': 'F1:obj-frag',
  'subject': 'Obama',
  'relation': 'nannte',
  'object': 'Direktoren',
  'subject_lemma': None,
  'object_lemma': 'direktor',
  'sentence': 'Obama nannte Mueller einen der besten Direktoren, die '
              'das FBI je gehabt habe.'}]


class TestClassInstances(unittest.TestCase):
    """The 46 en F1:obj-pp rows and the 6 de
    part-for-whole rows, verbatim from the wave records:
    each is refused by the gate, with a not_head ground
    surfaced."""

    def test_class_instances_refuse(self):
        for row in CLASS_INSTANCES:
            if (row["lang"], row["cell"], row["idx"]) in (
                    ("en", "legislation", 313),
                    ("en", "legislation", 417)):
                # Re-based and pinned separately below
                # (each a named landing delta).
                continue
            with self.subTest(lang=row["lang"],
                              cell=row["cell"], idx=row["idx"]):
                v = _verdict(
                    row["lang"], row["subject"], row["relation"],
                    row["object"], row["sentence"],
                    row["subject_lemma"], row["object_lemma"])
                self.assertEqual(v.status, tc.UNATTESTED)
                self.assertTrue(
                    any(e.endswith(":not_head")
                        for e in v.effects),
                    f"no not_head ground: {v.effects}")

    def test_idx313_rebased_by_d6(self):
        # NAMED LANDING DELTA (D-6): en legislation
        # idx 313, candidate (Menu, means, establishment).
        # This pin stood at UNATTESTED on the gate's
        # object:not_head ground. The sentence carries
        # "including, but not limited to, …" — the
        # rescue standing before the carrier. Under the
        # D-6 pairing premise the carrier is not
        # consumed by the constituent construction, the
        # sentence construction fires over the segment,
        # and the polarity refusal supersedes the
        # headship hold: the row is now REFUSED on
        # negated:sentence:not-sentence. The movement is
        # fail-closed and of the G-a4 segment-scope
        # genus (the negated constituent is "limited";
        # the candidate's proposition is not negated),
        # registered as the D-6 design's third expected
        # movement. This re-basing is presented for
        # Dongbum's explicit acceptance at the D-6
        # landing (the de3-e2 / M6-control precedent);
        # it is not the headship gate's own call, and no
        # other row of this class changes expectation.
        row = next(r for r in CLASS_INSTANCES
                   if (r["lang"], r["cell"], r["idx"])
                   == ("en", "legislation", 313))
        v = _verdict(
            row["lang"], row["subject"], row["relation"],
            row["object"], row["sentence"],
            row["subject_lemma"], row["object_lemma"])
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:sentence:not-sentence",
                      v.effects)

    def test_idx417_repinned_by_report_scope(self):
        # NAMED LANDING DELTA (report scope): en
        # legislation idx 417, candidate (label, must,
        # food). This pin stood at UNATTESTED on the
        # gate's object:not_head ground. The sentence's
        # quoted example ("50 percent less fat than
        # (reference food)") stands under the report
        # carrier "must state": with the quotative span
        # claimed as the carrier's complement, the
        # candidate's identification fails on the quoted
        # material itself, and the row is now REFUSED on
        # identification_failure:quote-curly. The row
        # stays non-attesting; only its ground moves,
        # and no other row of this class changes
        # expectation.
        row = next(r for r in CLASS_INSTANCES
                   if (r["lang"], r["cell"], r["idx"])
                   == ("en", "legislation", 417))
        v = _verdict(
            row["lang"], row["subject"], row["relation"],
            row["object"], row["sentence"],
            row["subject_lemma"], row["object_lemma"])
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("identification_failure:quote-curly",
                      v.effects)


class TestLegitimateShapes(unittest.TestCase):
    """Shapes the premise leaves standing."""

    def test_apposition_head_attests_apposed_name_refuses(self):
        s = ("Der Stützpunkt Tessalit liegt nahe der "
             "algerischen Grenze.")
        self.assertEqual(
            _verdict("de", "Stützpunkt", "liegt", "Grenze",
                     s).status, tc.ATTESTED)
        v = _verdict("de", "Tessalit", "liegt", "Grenze", s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:not_head", v.effects)

    def test_predicative_second_object(self):
        self.assertEqual(
            _verdict("de", "Obama", "nannte", "Mueller",
                     DE_NEWS_81).status, tc.ATTESTED)
        v = _verdict("de", "Obama", "nannte", "Direktoren",
                     DE_NEWS_81)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)

    def test_refuse_not_recover(self):
        # 'draft' is unread in the pack: it stays
        # unattested, and the dependent's head 'report'
        # is refused — the gate never rewrites a
        # candidate to the true head.
        s = ("GAO provided a copy of the draft of the "
             "report to DOD.")
        self.assertEqual(
            _verdict("en", "GAO", "provided", "copy",
                     s).status, tc.ATTESTED)
        for obj in ("draft", "report"):
            v = _verdict("en", "GAO", "provided", obj, s)
            self.assertEqual(v.status, tc.UNATTESTED)
            self.assertIn("object:not_head", v.effects)

    def test_prepositional_argument_opens_its_zone(self):
        s = ("Die Gesellschafter haften für die "
             "Verbindlichkeiten der Gesellschaft den "
             "Gläubigern als Gesamtschuldner persönlich.")
        self.assertEqual(
            _verdict("de", "Gesellschafter", "haften",
                     "Verbindlichkeiten", s).status,
            tc.ATTESTED)

    def test_independent_conjunct_attests(self):
        s = ("(5) For labeling purposes, the term common "
             "household measure or common household unit "
             "means cup, tablespoon, teaspoon, piece, "
             "slice, fraction (e.g., 1/4 pizza), "
             "ounce (oz).")
        self.assertEqual(
            _verdict("en", "measure", "means", "tablespoon",
                     s).status, tc.ATTESTED)

    def test_trailing_unread_tail(self):
        s = ("Der Vorstand berichtet dem Kreditausschuss "
             "regelmäßig.")
        self.assertEqual(
            _verdict("de", "Vorstand", "berichtet",
                     "Kreditausschuss", s).status,
            tc.ATTESTED)
        self.assertEqual(
            _verdict("de", "Vorstand", "berichtet",
                     "Kreditausschuss",
                     DE_CONTRACTS_15).status, tc.ATTESTED)
        v = _verdict("de", "Vorstand", "berichtet", "Risiko",
                     DE_CONTRACTS_15)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)

    def test_hyphen_fragment(self):
        self.assertEqual(
            _verdict("de", "Generalsekretär", "verlangte",
                     "Unterstützung", DE_NEWS_41).status,
            tc.ATTESTED)
        for subj in ("UN", "Gutteres"):
            v = _verdict("de", subj, "verlangte",
                         "Unterstützung", DE_NEWS_41)
            self.assertEqual(v.status, tc.UNATTESTED)
            self.assertIn("subject:not_head", v.effects)


class TestPricedShapes(unittest.TestCase):
    """Behaviours the design names and prices; the pins
    hold the price where it was struck."""

    def test_capitalised_modifier_election(self):
        s = "Das Brandenburger Tor liegt in Berlin."
        v = _verdict("de", "Tor", "liegt", "Berlin", s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:not_head", v.effects)
        self.assertEqual(
            _verdict("de", "Brandenburger", "liegt",
                     "Berlin", s).status, tc.ATTESTED)

    def test_abbreviation_cluster(self):
        s = "The FBI CIA taskforce announced a new route."
        self.assertEqual(
            _verdict("en", "taskforce", "announced", "route",
                     s).status, tc.ATTESTED)
        for subj in ("FBI", "CIA"):
            v = _verdict("en", subj, "announced", "route", s)
            self.assertEqual(v.status, tc.UNATTESTED)
            self.assertIn("subject:not_head", v.effects)

    def test_abbreviation_alone_elects_itself(self):
        s = "The FBI announced a new route."
        self.assertEqual(
            _verdict("en", "FBI", "announced", "route",
                     s).status, tc.ATTESTED)

    def test_abbreviation_modifier_head_subshape(self):
        s = "The FBI field office announced a new route."
        v = _verdict("en", "office", "announced", "route", s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertEqual(list(v.effects), ["subject:not_head"])
        self.assertEqual(
            _verdict("en", "field", "announced", "route",
                     s).status, tc.ATTESTED)
        v = _verdict("en", "FBI", "announced", "route", s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:not_head", v.effects)

    def test_the_one_true_cost(self):
        # administrative:215 — an unread title-case name
        # compound; the head-first reading refuses its
        # last element. Named as the premise's cost.
        v = _verdict("en", ADMIN_215["subject"],
                     ADMIN_215["relation_text"],
                     ADMIN_215["object"],
                     ADMIN_215["sentence"],
                     ADMIN_215["subject_lemma"],
                     ADMIN_215["object_lemma"])
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:not_head", v.effects)


class TestDeterminerFragment(unittest.TestCase):
    """A constituent of determiner material only, with
    no head of its own, bounds no constituent (§3.4's
    genitive reading: the determiner is a dependent of
    what follows); the constituent standing immediately
    after it carries its case evidence as its own. An
    unread genitive head therefore cannot strand a free
    fragment the election takes for the object."""

    FA = ("Die Firma liefert dem Händler des "
          "Handelsmaklers das Mehl.")
    FA_DORF = ("Die Firma liefert dem Händler des "
               "Dorfes das Mehl.")
    FA_CTRL = ("Die Firma liefert dem Händler des "
               "Monats das Mehl.")

    def test_unread_genitive_head_refuses(self):
        for sent, obj in ((self.FA, "Handelsmaklers"),
                          (self.FA_DORF, "Dorfes")):
            v = _verdict("de", "Firma", "liefert", obj, sent)
            self.assertEqual(v.status, tc.UNATTESTED)
            self.assertIn("object:not_head", v.effects)
            self.assertEqual(
                _verdict("de", "Firma", "liefert", "Mehl",
                         sent).status, tc.ATTESTED)

    def test_read_genitive_head_control(self):
        v = _verdict("de", "Firma", "liefert", "Monats",
                     self.FA_CTRL)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)
        self.assertEqual(
            _verdict("de", "Firma", "liefert", "Mehl",
                     self.FA_CTRL).status, tc.ATTESTED)

    def test_role_mark_controls(self):
        # A bare dative object attests; a dative
        # co-argument is excluded beside a standing
        # accusative; a dass-clause does not carry the
        # exclusion into the main clause.
        self.assertEqual(
            _verdict("de", "Vorstand", "berichtet", "Händler",
                     "Der Vorstand berichtet dem Händler."
                     ).status, tc.ATTESTED)
        s = "Die Firma liefert dem Händler das Mehl."
        v = _verdict("de", "Firma", "liefert", "Händler", s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)
        self.assertEqual(
            _verdict("de", "Firma", "liefert", "Mehl",
                     s).status, tc.ATTESTED)
        self.assertEqual(
            _verdict("de", "Vorstand", "berichtet", "Händler",
                     "Der Vorstand berichtet dem Händler, "
                     "dass die Firma Mehl liefert.").status,
            tc.ATTESTED)


class TestCommaSegmentedSuspension(unittest.TestCase):
    """The suspension is read over the whole
    comma-segmented coordination span: a determiner-led
    constituent whose head the pack does not read does
    not close at the commas the written form requires,
    and a lone unread member bound by the commas is a
    member of the open span, not a constituent of its
    own."""

    FB = ("Der Vorstand berichtet dem Risiko-, Kredit- "
          "und Prüfungsausschuss.")

    def test_three_member_suspension(self):
        for obj in ("Kredit", "Risiko"):
            v = _verdict("de", "Vorstand", "berichtet", obj,
                         self.FB)
            self.assertEqual(v.status, tc.UNATTESTED)
            self.assertIn("object:not_head", v.effects)
        self.assertEqual(
            _verdict("de", "Vorstand", "berichtet",
                     "Prüfungsausschuss", self.FB).status,
            tc.ATTESTED)

    def test_two_member_suspension_unchanged(self):
        s = ("Der Vorstand berichtet dem Risiko- und "
             "Kreditausschuss regelmäßig.")
        self.assertEqual(
            _verdict("de", "Vorstand", "berichtet",
                     "Kreditausschuss", s).status,
            tc.ATTESTED)
        v = _verdict("de", "Vorstand", "berichtet", "Risiko",
                     s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)


class TestUnreadAbstention(unittest.TestCase):
    """A wholly unread constituent is not decomposed:
    either element of it may fill the role."""

    def test_united_airlines(self):
        s = "United Airlines announced a new route."
        for subj in ("Airlines", "United"):
            self.assertEqual(
                _verdict("en", subj, "announced", "route",
                         s).status, tc.ATTESTED)


class TestAttribution(unittest.TestCase):
    """The gating instance's ground surfaces alongside
    the surfaced verdict's own effects."""

    def test_news_85(self):
        # NAMED LANDING DELTA (report scope): this row
        # stood at UNATTESTED with an attribution
        # structure — the surfaced instance's own ground
        # subject:not_named, and an object:not_head ground
        # belonging to another instance whose attestation
        # the gate downgraded, recorded alongside. The
        # sentence's second half is a quotation claimed
        # by the report carrier "said": with the quote
        # carved and claimed, an instance now refuses the
        # straddling candidate outright on
        # subject:other_subject instead of downgrading
        # it. The row stays non-attesting; the movement
        # carries a different cause, and the pin is
        # restated with it.
        v = _verdict("en", NEWS_85["subject"],
                     NEWS_85["relation_text"],
                     NEWS_85["object"],
                     NEWS_85["sentence"],
                     NEWS_85["subject_lemma"],
                     NEWS_85["object_lemma"])
        self.assertEqual(v.status, tc.REFUSED)
        self.assertEqual(list(v.effects),
                         ["subject:other_subject"])


class TestPreservedR5b(unittest.TestCase):
    """The R5-b movements the landing carries, in the
    harness's three-valued terms."""

    def test_de3_e2_holds(self):
        # A same-premise false keep inside a preserved
        # set: the stated object heads a genitive
        # dependent. The movement is premise-correct and
        # lands as a named delta.
        self.assertEqual(
            _three_valued("de", R5B_DE3_E2), "hold")

    def test_de3_n4_does_not_move(self):
        # The boundary-effect conversion judges the
        # nested instance's stock attestation first
        # under the deferred placement, and refuses on
        # the stock conditional ground: no movement,
        # and no ground substitution — the substitution
        # the in-instance placement produced was the
        # pre-emption's own artefact.
        self.assertEqual(
            _three_valued("de", R5B_DE3_N4), "hold")
        surf = _surface("de")
        cand = tc.candidate_for_relation(
            surf, R5B_DE3_N4["subject"],
            R5B_DE3_N4["relation"], R5B_DE3_N4["object"])
        cand = replace(cand, subject_lemma=None,
                       object_lemma=None)
        v = tc.template_verdict(
            surf, cand, R5B_DE3_N4["quote"],
            R5B_DE3_N4["quote"])
        self.assertEqual(v.status, tc.REFUSED)
        self.assertEqual(list(v.effects),
                         ["environment:conditional"])

    def test_es3_p2_holds(self):
        self.assertEqual(
            _three_valued("es", R5B_ES3_P2), "hold")

    def test_ko3_e7_does_not_move(self):
        self.assertEqual(
            _three_valued("ko", R5B_KO3_E7), "attest")


class TestDelimitationGuard(unittest.TestCase):
    """The gate refuses only on a constituency the
    readings draw over the instance's
    membership-delimited population: the constituent a
    refusal stands on is bounded by the readings, or
    the refusal's ground is the object constituent's
    own role-mark. Where the defeating constituency is
    not so bounded, the naming stands on the
    judgement's own role-filling."""

    def test_drawn_in_full_bare_phrase_refuses(self):
        # [audit reports] is one constituent, drawn in
        # full; its head is reports. English nominal
        # readings carry no case or role, so no closing
        # feature bounds the phrase — the drawn head
        # itself does. The modifier naming is refused;
        # the head naming attests.
        s = "GAO provided audit reports to the committee."
        v = _verdict("en", "GAO", "provided", "audit", s)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)
        self.assertEqual(
            _verdict("en", "GAO", "provided", "reports",
                     s).status, tc.ATTESTED)

    def test_es_formal_positive_refusal_stands(self):
        # [equipos, médicos] is drawn in full and
        # headed by médicos under the closing-token
        # reading; the refusal is premise-correct and
        # the row's accepted disposition (the es
        # re-examination list) stands on it.
        v = _verdict("es", "Logística Ibérica", "entrega",
                     "equipos médicos",
                     "Logística Ibérica entrega equipos "
                     "médicos.", "logística", "equipo")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)

    def test_ko_true_keep_restored_glue_s(self):
        # Census row 27: the subject check read the
        # whole pre-anchor field, gluing the subject to
        # the object NP's adnominal modifiers; the
        # slice is no delimited constituent, so the
        # refusal does not stand.
        v = _verdict(
            "ko", "총리는", "구축해", "협조체계를",
            "한 총리는 또 관계부처간 긴밀한 협조체계를 구축해, "
            "임박한 국가시험에 철저히 대비해줄 것을 당부했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_ko_true_keep_restored_swallow(self):
        # Census row 65: an unread run holding both
        # endpoints was assigned wholesale to the
        # subject; the object constituent inside it is
        # not decomposed for either endpoint, and the
        # naming stands.
        v = _verdict(
            "ko", "복지부·경찰청·소방청", "신설해",
            "국가자살대응실'을",
            "복지부·경찰청·소방청 합동 '국가자살대응실'을 신설해 "
            "지역에서 자살 사건을 신속하게 인지하고 출동·대응할 "
            "수 있도록 지원한다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_ko_row_186_residue_stays_held(self):
        # Row 186: the subject phrase's head is a read
        # closing nominal, so the phrase is delimited
        # and the refusal stands (on the current pack
        # the row also carries the occurrence layer's
        # refusal). The intra-phrase clause boundary is
        # another layer's question; the guard does not
        # release the row.
        v = _verdict(
            "ko", "대부분이", "하며", "협력을",
            "13건 대부분이 양국 원전산업 공급망 강화에 기여할 "
            "것이 유망한 협력을 내용으로 하며 구체적인 협력내용을 "
            "담은 LOI 등 5건의 예상 협력규모는 1조 1500억 원이다.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_kor_p6_attests(self):
        # The membership layer's row, restored: with
        # the 도록 declaration in force and the span's
        # tail run bounded to the clause the marker
        # closes, the span no longer swallows the
        # matrix object — 주민등록번호가 stands in the
        # level as the embedded clause's subject, and
        # the candidate attests. (The pin this replaces
        # held the row unattested on object:not_head
        # while the declaration stood withheld and the
        # run unbounded.)
        v = _verdict(
            "ko", "개인정보처리자", "보관한다", "주민등록번호",
            "개인정보처리자는 제24조제3항에도 불구하고 주민등록번호가 "
            "분실·도난·유출·위조·변조 또는 훼손되지 아니하도록 암호화 "
            "조치를 통하여 안전하게 보관하여야 한다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_kor_e2_stays_held(self):
        # The defeating constituent 확산방지 is a lone
        # token standing as its own phrase — exactly
        # bounded — so the refusal stands. Its wrongness
        # is the coordination reading's (the comma-split
        # conjuncts were not chained), a named gap
        # outside the election.
        v = _verdict(
            "ko", "전문기관", "지원한다", "기술",
            "이 경우 행정자치부장관 또는 대통령령으로 정하는 전문기관은 "
            "피해 확산방지, 피해 복구 등을 위한 기술을 지원할 수 있다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)


if __name__ == "__main__":
    unittest.main()
