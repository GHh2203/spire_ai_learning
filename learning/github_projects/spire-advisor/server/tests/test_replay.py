from spiremate.llm_companion import _pet_reply
import pytest
@pytest.mark.parametrize("raw,text,emotion",[
    ("[neutral] [mood=curious] 哎呀","哎呀","curious"),
    ("[neutral] 哈哈","哈哈","neutral"),
    ("【mood：SHY】 谢谢","谢谢","shy"),
    ("[mood=confused] 你好","你好","neutral"),
    ("[mood=happy][mood=sad] 赢啦","赢啦","happy"),
    ("[sad] 唔","唔","sad"),
    ("[攻击]是一个词","[攻击]是一个词","neutral"),
    ("[neutral][mood=curious]","","curious"),
])
def test_markers(raw,text,emotion):
    assert _pet_reply(raw)==(text,emotion)

def test_closing_markers():
    assert _pet_reply('[mood=curious] 好呀。[/mood]')==('好呀。','curious')
    assert _pet_reply('[neutral] 嗯。 【/mood】')==('嗯。','neutral')
