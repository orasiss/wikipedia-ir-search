"""Generate the PDF and four-slide presentation from real, measured results."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def main():
    p=argparse.ArgumentParser()
    for name in ('dev','holdout','http','index','version','students','repo','bucket','url','good-analysis','poor-analysis','out'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    load=lambda name:json.loads(Path(name).read_text())
    dev,hold,http=load(a.dev),load(a.holdout),load(a.http)
    for r,split,mode in [(dev,'dev','local'),(hold,'holdout','local'),(http,'all','http')]:
        if r['split']!=split or r['mode']!=mode or r['index']['sample_limit'] is not None or not r['index']['pagerank_loaded'] or not r['index']['pageviews_loaded']:
            raise ValueError('Full corpus, real signals and correct evaluation split/mode required')
    if a.version not in http['summary'] or a.version not in hold['summary'] or a.version not in dev['summary']: raise ValueError('Selected version missing')
    if any(r['index']!=dev['index'] for r in [hold,http]): raise ValueError('Experiments use different manifests')
    if load(Path(a.index)/'manifest.json')!=dev['index']: raise ValueError('Index manifest differs from evaluation')
    if len(http['rows'])!=30 or len(hold['rows'])!=50 or len(dev['rows'])!=100: raise ValueError('Incomplete evaluation')
    if any(r['error'] for group in (dev,hold,http) for r in group['rows']): raise ValueError('Fix failed queries before generating the report')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['cosine','bm25','hybrid','phrase','popularity']; chosen=hold['summary'][a.version]; deployed=http['summary'][a.version]
    for key,title,ylabel in [('quality','Retrieval quality by version','Harmonic mean of P@5 and F1@30'),('seconds','Local average retrieval time by version','Seconds')]:
        fig,ax=plt.subplots(figsize=(7.2,2.6)); x=list(range(len(labels))); w=.35
        ax.bar([i-w/2 for i in x],[dev['summary'][v][key] for v in labels],w,label='Development (20)')
        ax.bar([i+w/2 for i in x],[hold['summary'][v][key] for v in labels],w,label='Holdout (10)')
        ax.set_xticks(x,labels); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/(key+'.png'),dpi=160); plt.close(fig)
    selected=[r for r in hold['rows'] if r['version']==a.version]; good=max(selected,key=lambda r:r['quality']); poor=min(selected,key=lambda r:r['quality'])
    good_note=Path(a.good_analysis).read_text().strip(); poor_note=Path(a.poor_analysis).read_text().strip()
    if not good_note or not poor_note: raise ValueError('Write the actual qualitative findings before generating the report')
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='Body12',fontName='Helvetica',fontSize=12,leading=18,spaceAfter=8)); styles.add(ParagraphStyle(name='Head12',fontName='Helvetica-Bold',fontSize=12,leading=18,spaceBefore=10,spaceAfter=7)); styles.add(ParagraphStyle(name='SmallAppendix',fontName='Helvetica',fontSize=10,leading=14))
    story=[]
    def para(s): story.append(Paragraph(escape(str(s)),styles['Body12']))
    def head(s): story.append(Paragraph(escape(s),styles['Head12']))
    def page(): story.append(PageBreak())
    head('Information Retrieval | Final project: English Wikipedia search')
    para(a.students); para('Repository: '+a.repo); para('Public index: '+a.bucket); para('Search endpoint: '+a.url)
    head('1. Corpus and architecture'); para(f"Indexed {dev['index']['documents']:,} articles. Spark generates unstemmed inverted indexes for article text, titles and incoming anchors. Each term is mapped to a shard containing document IDs and term frequencies. Offline preparation replaces article IDs with dense row numbers and computes body lengths and exact TF-IDF norms. The serving process memory-maps the resulting files and reads postings locally; no query results are cached and no external service is called at query time.")
    head('2. Mandatory ranking methods'); para('The body endpoint computes cosine similarity using raw term frequency times log10(N/df), with document and query L2 normalization. The title and anchor endpoints count distinct matched terms and return all matches. The two signal endpoints return PageRank from Assignment 3 and aggregated August 2021 English Wikipedia user pageviews in input ID order.')
    page(); head('3. Experiments and evaluation'); para('A fixed seeded partition of the 30 supplied training queries assigns 20 to development and 10 to holdout. The five versions are: cosine baseline, BM25 (k1=1.2, b=0.75), a weighted combination of body/title/anchor BM25 and title coverage, title phrase reranking, and a bounded popularity prior. The ranking version must be selected using development results only. The holdout is an internal check, not the hidden course test set.')
    for v in labels:
        d=dev['summary'][v]; h=hold['summary'][v]; para(f"{v}: development quality {d['quality']:.3f}, holdout quality {h['quality']:.3f}; development AP@10 {d['ap10_staff']:.3f}, holdout AP@10 {h['ap10_staff']:.3f}.")
    story.append(Image(str(out/'quality.png'),width=475,height=172)); para('Quality is the harmonic mean of P@5 and F1@30, calculated with the rounding and conventions of the supplied notebook.')
    page(); head('4. Efficiency and selected version'); story.append(Image(str(out/'seconds.png'),width=475,height=172)); para(f"Selected version: {a.version}. Development quality: {dev['summary'][a.version]['quality']:.3f}. Holdout quality: {chosen['quality']:.3f}. The deployed engine was evaluated over all 30 supplied queries via HTTP: average retrieval time {deployed['seconds']:.3f}s; maximum {deployed['max_seconds']:.3f}s; observed errors or over-35-second queries: {deployed['timeouts']}. These measurements do not guarantee hidden-test performance.")
    para('Efficiency techniques: contiguous binary posting lists, memory-mapped files, vectorized scoring, bounded phrase reranking and partial top-k selection. These reduce allocation and avoid remote I/O during retrieval. Local evaluation excludes HTTP/network time, while the deployment evaluation includes it.')
    page(); head('5. Qualitative evaluation: high-quality holdout query'); para(f"Query: {good['query']} | quality: {good['quality']:.3f}")
    for i,r in enumerate(good['top10'],1): para(f"{i}. {r['title']} ({'judged relevant' if r['relevant'] else 'not in supplied judgments'})")
    para(good_note)
    page(); head('6. Qualitative evaluation: lower-quality holdout query'); para(f"Query: {poor['query']} | quality: {poor['quality']:.3f}")
    for i,r in enumerate(poor['top10'],1): para(f"{i}. {r['title']} ({'judged relevant' if r['relevant'] else 'not in supplied judgments'})")
    para(poor_note)
    page(); head('Appendix | Complete local index inventory (outside page limit)')
    for f in sorted(Path(a.index).rglob('*')):
        if f.is_file(): story.append(Paragraph(escape(f'{f.relative_to(a.index)}  {f.stat().st_size/1024/1024:,.3f} MiB'),styles['SmallAppendix']))
    def footer(c,d): c.setFont('Helvetica',9); c.drawRightString(550,28,str(d.page))
    SimpleDocTemplate(str(out/'report.pdf'),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
    from pptx import Presentation
    from pptx.util import Inches,Pt
    from pptx.dml.color import RGBColor
    prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
    def slide(title,lines,image=None):
        s=prs.slides.add_slide(prs.slide_layouts[6]); bg=s.background.fill; bg.solid(); bg.fore_color.rgb=RGBColor(247,249,252)
        box=s.shapes.add_textbox(Inches(.65),Inches(.35),Inches(12),Inches(.9)); tf=box.text_frame; tf.text=title; tf.paragraphs[0].font.size=Pt(32); tf.paragraphs[0].font.bold=True; tf.paragraphs[0].font.color.rgb=RGBColor(17,49,77)
        width=5 if image else 12
        box=s.shapes.add_textbox(Inches(.7),Inches(1.4),Inches(width),Inches(5.6)); tf=box.text_frame; tf.word_wrap=True
        for j,line in enumerate(lines):
            p=tf.paragraphs[0] if j==0 else tf.add_paragraph(); p.text=line; p.font.size=Pt(22); p.space_after=Pt(20); p.font.color.rgb=RGBColor(35,49,63)
        if image: s.shapes.add_picture(str(image),Inches(5.7),Inches(2),width=Inches(7))
    slide('English Wikipedia search engine',[a.students,f"{dev['index']['documents']:,} articles",'Three local inverted indexes; six required endpoints','Offline Spark indexing and local memory-mapped retrieval'])
    slide('Ranking experiments',['Cosine → BM25 → hybrid','Phrase reranking and popularity prior','20 development and 10 holdout queries',f'Selected: {a.version}'],out/'quality.png')
    slide('Efficiency and deployment',[f"HTTP average: {deployed['seconds']:.3f} s",f"HTTP maximum: {deployed['max_seconds']:.3f} s",'Vectorized scores and partial top-k','No result cache'],out/'seconds.png')
    slide('Qualitative findings and next steps',[f"Strong query: {good['query']}",f"Weak query: {poor['query']}",f"Holdout quality: {chosen['quality']:.3f}",'See report for inspected top-10 results and failure analysis.'])
    prs.save(out/'presentation.pptx')
    print('Created report.pdf and presentation.pptx; verify layout and appendices before submission.')

if __name__=='__main__': main()
