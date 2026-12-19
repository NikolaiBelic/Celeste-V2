import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import "./MarkdownContent.css";


type MarkdownContentProps = {
  content: string;
};


export function MarkdownContent({
  content,
}: MarkdownContentProps) {

  return (
    <div className="markdown-content">

      <Markdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        components={{
          a: ({ children }) => (
            <span className="markdown-link">
              {children}
            </span>
          ),

          img: ({ alt }) => (
            <span className="markdown-image-placeholder">
              [Image{alt ? `: ${alt}` : ""}]
            </span>
          ),

          table: ({ children }) => (
            <div className="markdown-table-container">
              <table>{children}</table>
            </div>
          ),
        }}
      >
        {content}
      </Markdown>

    </div>
  );
}