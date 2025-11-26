import ast,re,json,os
from math import sqrt
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    _M=SentenceTransformer('all-MiniLM-L6-v2')
except Exception:
    _M=None
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Levenshtein import ratio as lev_ratio
from radon.complexity import cc_visit
from radon.raw import analyze as raw_analyze
try:
    from tree_sitter_languages import get_parser
except Exception:
    get_parser=None
import gradio as gr

def ncode(s):
    s = re.sub(r"(?s)'''.*?'''", '', s)
    s = re.sub(r'(?s)\"\"\".*?\"\"\"', '', s)
    s = re.sub(r'//.*', '', s)
    s = re.sub(r'#.*', '', s)
    return s

class V(ast.NodeTransformer):
    def visit_Name(self,n): return ast.copy_location(ast.Name(id='v',ctx=n.ctx),n)
    def visit_arg(self,n): return ast.copy_location(ast.arg(arg='a'),n)
    def visit_Constant(self,n): return ast.copy_location(ast.Constant(value=0),n)

def ast_seq(s):
    try:
        t=ast.parse(ncode(s))
        rt=V().visit(t)
        return ' '.join(type(x).__name__ for x in ast.walk(rt))
    except Exception:
        return ''

def tfidf_sim(a,b):
    try:
        v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit([a,b])
        m=v.transform([a,b])
        return float(cosine_similarity(m[0],m[1])[0,0])
    except Exception:
        return 0.0

def radon_feats(s):
    try:
        cs=sum([c.complexity for c in cc_visit(s)])
    except Exception:
        cs=0.0
    try:
        r=raw_analyze(s)
        size=float(r.loc)
    except Exception:
        size=0.0
    return [cs,size]

def radon_sim(a,b):
    x=radon_feats(a); y=radon_feats(b)
    d=sqrt((x[0]-y[0])**2+(x[1]-y[1])**2)
    return 1.0/(1.0+d)

def detect_language(code):
    code_l = code.lower()
    if "#include" in code_l or "std::" in code_l or code_l.strip().startswith("int main") or "printf(" in code_l:
        return "cpp"
    if "public static void main" in code_l or "system.out.println" in code_l:
        return "java"
    if "console.log" in code_l or "=>" in code_l or "function " in code_l:
        return "javascript"
    if "package main" in code_l or "fmt." in code_l:
        return "go"
    if "fn main" in code_l or "println!(" in code_l:
        return "rust"
    if code_l.strip().startswith("def ") or "import " in code_l or "print(" in code_l or ("\n" in code_l and ":" in code_l and "    " in code_l):
        return "python"
    braces = code_l.count("{") + code_l.count("}")
    semis = code_l.count(";")
    if braces > 0 or semis > 3:
        return "javascript"
    return "python"


def emb_sim(a,b):
    if _M is None: return None
    v=_M.encode([a,b],show_progress_bar=False)
    return float(cosine_similarity([v[0]],[v[1]])[0,0])

def split_funcs_py(s):
    out=[]
    try:
        t=ast.parse(s)
        for n in t.body:
            if isinstance(n,ast.FunctionDef):
                a=n.lineno-1
                b=n.end_lineno
                lines=s.splitlines()[a:b]
                out.append(('\n'.join(lines),a,b))
    except Exception:
        pass
    if not out:
        out=[(s,0,len(s.splitlines()))]
    return out

def extract_functions_ts(code,lang):
    if get_parser is None:
        raise Exception('no-ts')
    p=get_parser(lang)
    b=code.encode()
    t=p.parse(b)
    root=t.root_node
    fn_types=set([
        "function_definition","function_declaration","method_declaration",
        "method_definition","function","arrow_function","function_definition"
    ])
    res=[]
    def w(n):
        if n.type in fn_types:
            s=n.start_point[0]; e=n.end_point[0]
            lines=code.splitlines()[s:e+1]
            res.append(('\n'.join(lines),s,e))
        for c in n.children:
            w(c)
    w(root)
    if not res:
        res=[(code,0,len(code.splitlines()))]
    return res

def explain_score(m):
    s=m['score']
    if s>=0.8:
        lvl='HIGH'
    elif s>=0.5:
        lvl='MEDIUM'
    else:
        lvl='LOW'
    return f"""Overall Similarity: {round(s*100)}%
Risk Level: {lvl}

Breakdown:
• Structure Similarity: {round(m['ast']*100)}%
• Keyword/Text Similarity: {round(m['tfidf']*100)}%
• Complexity Match: {round(m['radon']*100)}%
• Semantic/Deep Match: {round(m['embed']*100)}%

Meaning:
- Structure: {'Very similar' if m['ast']>0.8 else 'Different'}
- Text Keywords: {'Some words match' if m['tfidf']>0.4 else 'Different words'}
- Logic Complexity: {'Same logic steps' if m['radon']>0.8 else 'Logic differs'}
- Deep Logic: {'Logic closely matches' if m['embed']>0.7 else 'Different logic'}
"""

def pairwise(a,b,lang='python'):
    sa=ncode(a); sb=ncode(b)
    try:
        fa=extract_functions_ts(sa,lang)
        fb=extract_functions_ts(sb,lang)
    except Exception:
        fa=split_funcs_py(sa) if lang=='python' else [(sa,0,len(sa.splitlines()))]
        fb=split_funcs_py(sb) if lang=='python' else [(sb,0,len(sb.splitlines()))]
    res=[]
    for ia,(sa_block,sa_s,sa_e) in enumerate(fa):
        for ib,(sb_block,sb_s,sb_e) in enumerate(fb):
            s_ast=lev_ratio(ast_seq(sa_block),ast_seq(sb_block))
            s_tf=tfidf_sim(sa_block,sb_block)
            s_rad=radon_sim(sa_block,sb_block)
            s_emb=emb_sim(sa_block,sb_block)
            s_emb=s_emb if s_emb is not None else 0.0
            score=0.45*s_ast+0.3*s_tf+0.15*s_rad+0.1*s_emb
            res.append({
                'a_idx':ia,'b_idx':ib,
                'a_range':(sa_s,sa_e),'b_range':(sb_s,sb_e),
                'score':round(score,4),
                'ast':round(s_ast,4),'tfidf':round(s_tf,4),'radon':round(s_rad,4),'embed':round(s_emb,4)
            })
    res=sorted(res,key=lambda x:-x['score'])
    return res

def simple_highlight(s, start_line, end_line, marker='<<MATCH>>'):
    lines=s.splitlines()
    for i in range(start_line, min(end_line, len(lines))):
        lines[i]=marker+lines[i]+marker
    return '\n'.join(lines)

CORPUS={}

def ingest(id,code,lang='python'):
    CORPUS[id]={'code':code,'lang':lang}
    return {"ok":True,"id":id}

def search_corpus(q,k=5,lang='python'):
    if _M is None:
        return {"err":"embeddings not available"}
    v=_M.encode([q],show_progress_bar=False)[0]
    out=[]
    for k_id,rec in CORPUS.items():
        vv=_M.encode([rec['code']],show_progress_bar=False)[0]
        sc=float(cosine_similarity([v],[vv])[0,0])
        out.append((k_id,sc))
    out=sorted(out,key=lambda x:-x[1])[:k]
    return out

def run_compare(a_txt,b_txt,a_file,b_file,lang):
    a=a_txt.strip() if a_txt.strip() else (a_file.read().decode('utf8') if a_file else '')
    b=b_txt.strip() if b_txt.strip() else (b_file.read().decode('utf8') if b_file else '')
    if not a or not b:
        return "Provide both snippets","","","", ""
    det_a = detect_language(a)
    det_b = detect_language(b)
    used_lang = lang
    warning = ""
    if det_a == det_b:
        used_lang = det_a
    else:
        warning = f"Warning: detected languages differ: A={det_a}, B={det_b}. Using A's language ({det_a}) for the comparison.\n\n"
        used_lang = det_a
    r = pairwise(a,b,used_lang)
    top = r[0] if r else None
    highlighted_a = a
    highlighted_b = b
    if top:
        matches=[m for m in r if m['score']>0.4][:10]
        for m in matches:
            aa_s,aa_e=m['a_range']; bb_s,bb_e=m['b_range']
            highlighted_a=simple_highlight(highlighted_a,aa_s,aa_e,'>>>')
            highlighted_b=simple_highlight(highlighted_b,bb_s,bb_e,'>>>')
        expl = warning + explain_score(top)
        expl = f"Detected: A={det_a}, B={det_b}   |  Dropdown: {lang}\n\n" + expl
    else:
        expl = warning + f"Detected: A={det_a}, B={det_b}   |  Dropdown: {lang}\n\nNo similarity found"
    return expl, highlighted_a + "\n\n----\n\n" + highlighted_b, json.dumps(r[:50], indent=2), det_a, det_b

def run_ingest(id,txt,file,lang):
    code=txt.strip() if txt.strip() else (file.read().decode('utf8') if file else '')
    if not code or not id:
        return {"ok":False,"err":"provide id and code"}
    return ingest(id,code,lang)

def run_search(q,k,lang):
    return search_corpus(q,int(k),lang)

with gr.Blocks(title="Advanced Code Plagiarism — Gradio") as demo:
    gr.Markdown("## Advanced Code Plagiarism Detector by Jerry")
    with gr.Tab("Compare"):
        with gr.Row():
            with gr.Column():
                a_txt=gr.Textbox(label="Code A (paste)",lines=15)
                a_file=gr.File(label="Or upload file A")
            with gr.Column():
                b_txt=gr.Textbox(label="Code B (paste)",lines=15)
                b_file=gr.File(label="Or upload file B")
        lang=gr.Dropdown(choices=['python','javascript','java','c','cpp','typescript','go','rust'],value='python',label="Language")
        cmp_btn=gr.Button("Compare")
        out_sum=gr.Textbox(label="Summary / Explanation",lines=8)
        out_highlight=gr.Textbox(label="Highlighted Code (A then B)",lines=30)
        out_json=gr.Code(label="Detailed matches (json)")
        det_a_box=gr.Textbox(label="Detected language (A)", interactive=False)
        det_b_box=gr.Textbox(label="Detected language (B)", interactive=False)
        cmp_btn.click(fn=run_compare, inputs=[a_txt,b_txt,a_file,b_file,lang],outputs=[out_sum,out_highlight,out_json,det_a_box,det_b_box])
    with gr.Tab("Corpus"):
        with gr.Row():
            cid=gr.Textbox(label="Corpus id")
            c_txt=gr.Textbox(label="Code to ingest",lines=8)
            c_file=gr.File(label="Or upload code file")
            c_lang=gr.Dropdown(choices=['python','javascript','java','c','cpp','typescript','go','rust'],value='python',label="Language")
            ing_btn=gr.Button("Ingest")
            ing_out=gr.JSON()
            ing_btn.click(fn=run_ingest,inputs=[cid,c_txt,c_file,c_lang],outputs=ing_out)
        gr.Markdown("**Search corpus (requires sentence-transformers installed)**")
        s_q=gr.Textbox(label="Query code/text",lines=3)
        s_k=gr.Number(label="k",value=5)
        s_btn=gr.Button("Search")
        s_out=gr.JSON()
        s_btn.click(fn=run_search,inputs=[s_q,s_k,c_lang],outputs=s_out)
    gr.Markdown("Notes: embeddings optional. For multi-language function-level parsing install `tree_sitter_languages` and `tree_sitter`.")
# demo.launch(server_name="localhost",server_port=7860,share=False)
# demo.launch(ssr_mode=False)
import os
demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    ssr_mode=False
)