"""Renting the GPU host: vast.ai, the rented machine, and when to rent (decision 0007).

    vast.py      vast.ai's REST API: offers, create, instances, destroy, credit
    offers.py    which offers suit, and in what order (expected cost of a session)
    host.py      the rented machine over SSH: upload, start, the tunnel
    tokens.py    the checks before renting: Hugging Face token, the image on Docker Hub
    policy.py    when to rent and release: a pure function of demand, session and clock
    sessions.py  the demand query and the gpu_sessions rows
    manager.py   the gpu-manager service: the loop, and the HTTP API the web app calls

gpu/rent.py is the manual command line over the same functions.
"""
