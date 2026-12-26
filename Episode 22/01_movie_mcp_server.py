from fastmcp import FastMCP

SHOWS = {
    "Starfall Odyssey": 10,
    "The Last Monsoon": 5,
    "Midnight Heist": 0,
}

BOOKED = {movie: 0 for movie in SHOWS}

mcp = FastMCP("Movie Booking")

@mcp.tool()
def list_movies() -> str:
    """List the movies that are playing and how many tickets are left."""
    lines = [f"{movie}: {tickets} tickets left" for movie, tickets in SHOWS.items()]
    return "\n".join(lines)

@mcp.tool()
def book_ticket(movie: str, tickets: int = 1) ->str:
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

if __name__=="__main__":
    mcp.run()
