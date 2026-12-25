from pathlib import Path
import json
import pandas as pd
import streamlit as st
from model.predict import inference
from model.preprocess import TOPICS

st.set_page_config(page_title="PressLens · News desk",page_icon="📰",layout="wide")
root = Path(__file__).parent
metrics = json.loads((root/'reports/metrics.json').read_text())
samples = {
    'Orbit': 'Astronomers used a new space telescope to detect water vapor in the atmosphere of a distant planet. The research team analyzed infrared light captured by the satellite.',
    'Markets': 'Shares surged on Wall Street after the bank reported quarterly profits above expectations. Investors welcomed rising revenue and a higher dividend.',
    'Final': 'The striker scored two goals in the final minutes of the match to win the league championship. The coach praised the team after the victory.',
    'Diplomacy': 'The UN Security Council urged both governments to resume peace talks after a ceasefire collapsed near the border. Diplomats will meet on Monday.',
    'Mixed': 'The software company reported quarterly profits after launching new computer chips and expanding its cloud computing business.'
}
st.markdown("""
<style>
.block-container{max-width:1160px;padding-top:3.5rem}
.mast{border-top:4px solid #16333c;border-bottom:1px solid #a5b8b6;padding:10px 0;
font: bold 12px monospace;letter-spacing:1.5px;color:#006c5d}
.logo{font:bold 52px Georgia;letter-spacing:-2px;margin:12px 0 0}
.result{background:#12363d;color:white;padding:20px 24px;border-radius:14px;margin-bottom:16px}
.result small{color:#a8e5d2;font:12px monospace;letter-spacing:2px}
.result strong{display:block;font: bold 38px Georgia;margin:7px 0}
</style>
<div class="mast">NEWSROOM &nbsp; / &nbsp; EDITORIAL TOOLS <span style="float:right">EN · 04 DESKS</span></div>
<div class="logo">Press<span style="color:#007567">Lens</span></div>
""",unsafe_allow_html=True)
st.write("Route an English story to the right desk and see which words shaped the decision.")
single,batch,report = st.tabs(['Story desk','Batch review','Model report'])
def example(key):
    st.session_state.story = samples.get(key,'')
with single:
    left,right = st.columns([1.15,1],gap='large')
    with left:
        st.subheader('Story input')
        with st.container(horizontal=True):
            for label in [*samples,'Clear']:
                st.button(label,on_click=example,args=(label,))
        if 'story' not in st.session_state:
            example('Orbit')
        story = st.text_area('Headline and lead',key='story',height=184,max_chars=12000,
                             placeholder='Paste an English news story…')
        st.caption(f'{len(story.split())} words · Results update when you leave the text box.')
        st.caption('Best with a short news lead. Every valid story is assigned to one of four desks, even if it falls outside their scope.')
    with right:
        try:
            result = inference(story)
        except ValueError as error:
            st.info(str(error))
        else:
            st.markdown(f"""<div class="result"><small>SUGGESTED DESK</small>
            <strong>{result['topic']}</strong>Runner-up &nbsp; {result['runner']} &nbsp; · &nbsp; Gap {result['gap']:.3f}</div>""",unsafe_allow_html=True)
            st.markdown('**Words favoring the suggested desk**')
            words = [f'{word}  +{val:.3f}' for word,val in result['terms'] if val>0][:6]
            st.markdown('  '.join(f':green-background[{word}]' for word in words) or 'No positive terms.')
            st.caption('Each value adds to the score gap over the runner-up. The gap is an SVM margin difference, not a probability.')
            with st.expander('Inspect scores and opposing words'):
                for topic,score in result['scores'].items():
                    st.text(f'{topic:14} {score:+.4f}')
                st.write('Favoring the runner-up')
                st.text(' · '.join(f'{w} {v:.3f}' for w,v in result['terms'][::-1][:6] if v<0) or 'None')
                st.caption(f"Intercept difference {result['intercept']:+.4f} · {result['count']} distinct features")
with batch:
    st.subheader('Review a queue of stories')
    st.write('Upload a UTF-8 CSV with a text column. Up to 200 stories and 2 MB per file.')
    st.download_button('Get sample CSV',pd.DataFrame({'text':list(samples.values())}).to_csv(index=False),'sample.csv')
    file = st.file_uploader('Stories',type='csv')
    if file:
        try:
            if file.size>2000000:
                raise ValueError('File exceeds 2 MB.')
            df = pd.read_csv(file,nrows=201,keep_default_na=False,dtype=str)
            if 'text' not in df or not 1<=len(df)<=200:
                raise ValueError('Include a text column and 1–200 rows.')
            rows=[]
            for i,value in enumerate(df.text,1):
                try:
                    r=inference(value)
                    rows.append([i,r['topic'],r['runner'],round(r['gap'],4)])
                except ValueError:
                    rows.append([i,'Review input',None,None])
            table=pd.DataFrame(rows,columns=['row','desk','runner_up','gap'])
            st.dataframe(table,hide_index=True)
            st.download_button('Download decisions',table.to_csv(index=False),'desks.csv')
        except (ValueError,UnicodeError,pd.errors.ParserError) as error:
            st.error(str(error))
with report:
    st.subheader('Official AG News test split')
    for col,label,value in zip(st.columns(3),['Accuracy','Macro F1','Test stories'],
                                [f"{metrics['accuracy']:.2%}",f"{metrics['macro_f1']:.2%}",'7,600']):
        col.metric(label,value)
    chart,notes=st.columns(2)
    chart.image(str(root/'reports/confusion.png'))
    notes.markdown('''#### Where errors concentrate
Of 628 mistakes, **272** were swaps between Business and Sci/Tech. A software earnings story can easily fit both.

Sports had the highest recall at **98.16%**. Business had the lowest at **89.05%**.

**Method** · TF-IDF and Linear SVM, C = 0.5. Trained on 119,094 stories. The historical benchmark cannot guarantee performance on current headlines or other languages.''')
    st.dataframe(pd.DataFrame({t:metrics['report'][t] for t in TOPICS}).T.round(4))
st.divider()
st.caption('PressLens   /   Ashraf Mohamed Hebish   ·   Route AI/ML   ·   AG News')
