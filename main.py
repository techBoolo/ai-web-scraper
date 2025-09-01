from bs4 import BeautifulSoup
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import AsyncChromiumLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, HttpUrl

# --- LLM and Prompt Setup ---
# Initialize the LLM
llm = init_chat_model("llama3", model_provider="ollama")

# Create a prompt template for summarization
prompt = ChatPromptTemplate.from_template(
    "Please provide a concise summary of the following text:\n\n"
    "TEXT: {text}\n\n"
    "SUMMARY:"
)

# Create the summarization chain
summarize_chain = prompt | llm | StrOutputParser()


# --- FastAPI App ---
app = FastAPI()
templates = Jinja2Templates(directory="templates")


class ScrapeRequest(BaseModel):
    """Request model for the scrape endpoint."""

    url: HttpUrl


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serves the initial HTML page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/summarize")
async def summarize(scrape_request: ScrapeRequest):
    """Scrapes a URL and returns a summary of its content."""
    url = str(scrape_request.url)
    try:
        # Use AsyncChromiumLoader to fetch the page content after JS rendering
        loader = AsyncChromiumLoader([url])
        docs = await loader.aload()

        if not docs:
            return JSONResponse(
                status_code=400,
                content={"error": f"Could not load content from {url}"},
            )

        html_content = docs[0].page_content
        if html_content.startswith("Error:"):
            return JSONResponse(
                status_code=400,
                content={"error": f"Failed to scrape {url}. Details: {html_content}"},
            )

        # Parse the HTML and extract text
        soup = BeautifulSoup(html_content, "html.parser")

        # Remove script and style elements
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()

        text = soup.get_text()

        # Clean up the text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        cleaned_text = "\n".join(chunk for chunk in chunks if chunk)

        if not cleaned_text:
            return JSONResponse(
                status_code=400,
                content={"error": "Could not extract any text from the URL."},
            )

        # Generate the summary
        summary = await summarize_chain.ainvoke({"text": cleaned_text})

        return {"summary": summary}

    except ImportError:
        # This error is raised if playwright is not installed.
        return JSONResponse(
            status_code=500,
            content={"error": "Playwright is not installed. Please run 'pip install playwright' and 'playwright install'"},
        )
    except Exception as e:
        return JSONResponse(
            status_code=500, content={"error": f"An unexpected error occurred: {str(e)}"}
        )
