"""A simple MCP server for the Episode 20 movie booking app.

There is no LLM in here. The server only offers tools; the model lives in
the client (Claude Desktop, MCP Inspector, or your own agent).

Run it:
    pip install fastmcp
    fastmcp dev inspector "Episode 22/01_movie_mcp_server.py"   # opens the MCP Inspector
"""

from fastmcp import FastMCP

SHOWS = {
    "Starfall Odyssey": 10,
    "The Last Monsoon": 5,
    "Midnight Heist": 0,
}

BOOKED = {movie: 0 for movie in SHOWS}  # tickets booked so far, so we can cancel them

mcp = FastMCP("Movie Booking")


@mcp.tool()
def list_shows() -> str:
    """List the movies that are playing and how many tickets are left."""
    lines = [f"{movie}: {tickets} tickets left" for movie, tickets in SHOWS.items()]
    return "\n".join(lines)


@mcp.tool()
def book_tickets(movie: str, tickets: int = 1) -> str:
    """Book tickets for a movie.

    Args:
        movie: Name of the movie, e.g. "Starfall Odyssey"
        tickets: How many tickets to book
    """
    movie = movie.title()
    if movie not in SHOWS:
        return f"{movie} is not playing"
    if tickets < 1:
        return "Book at least 1 ticket"
    if tickets > SHOWS[movie]:
        return f"Sorry, only {SHOWS[movie]} tickets left for {movie}"
    SHOWS[movie] -= tickets
    BOOKED[movie] += tickets
    return f"Booked {tickets} tickets for {movie}"


@mcp.tool()
def cancel_booking(movie: str, tickets: int = 1) -> str:
    """Cancel booked tickets for a movie and give the seats back.

    Args:
        movie: Name of the movie, e.g. "Starfall Odyssey"
        tickets: How many tickets to cancel
    """
    movie = movie.title()
    if movie not in SHOWS:
        return f"{movie} is not playing"
    if tickets < 1:
        return "Cancel at least 1 ticket"
    if tickets > BOOKED[movie]:
        return f"You have only {BOOKED[movie]} tickets booked for {movie}"
    BOOKED[movie] -= tickets
    SHOWS[movie] += tickets
    return f"Cancelled {tickets} tickets for {movie}"


if __name__ == "__main__":
    mcp.run()  # talks over stdio, which is what Claude Desktop uses
