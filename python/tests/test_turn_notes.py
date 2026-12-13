from langchain_core.messages import AIMessage

from kare.aux_model import AuxModel
from kare.followups import FOLLOWUP_INSTRUCTIONS, FollowUps
from kare.host import FinishedTurn
from kare.memory_extract import MemoryExtractor
from kare.testing import ScriptedChatModel, StaticModels
from kare.turn_notes import TurnNotes


async def test_a_part_runs_alone_with_its_own_prompt_when_the_other_does_not_want_the_turn():
    model = ScriptedChatModel(responses=[AIMessage('["When does it end?"]')])
    aux = AuxModel(StaticModels(model), "aux")
    saved = []

    async def nothing(configurable, memories):
        pass

    async def save(configurable, found):
        saved.append(found)

    notes = TurnNotes(
        aux,
        MemoryExtractor(aux, nothing, when=lambda turn: False),
        FollowUps(aux, save),
    )
    turn = FinishedTurn(
        thread_id="t",
        run_id="r",
        turn=1,
        question="How long is the lease?",
        answer="Three years.",
        content_seen=False,
        configurable={},
    )

    await notes.after_turn(turn)

    assert saved == [["When does it end?"]]
    assert len(model.calls) == 1
    assert model.calls[0][0].content == FOLLOWUP_INSTRUCTIONS.replace("{count}", "3")
