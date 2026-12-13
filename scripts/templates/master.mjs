import { Presentation, PresentationFile } from '@oai/artifact-tool';
const p=Presentation.create({slideSize:{width: 180*96/25.4, height: 72*96/25.4}});
const slide=p.slides.add();
slide.background.fill='#ffffff';
const deck=await PresentationFile.exportPptx(p);
await deck.save('./base.pptx');
