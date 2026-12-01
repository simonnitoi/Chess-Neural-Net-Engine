import chess
import chess.pgn
import numpy as np
import torch
import io
import zstandard as zstd

if __name__ == "__main__":
    # SETTINGS
    database_file_name = "lichess_elite_2021-10.pgn"
    print(f"Database -> {database_file_name}")

    games_per_turn = 100000
    turns = 5
    print(f"Games -> {turns} x {games_per_turn}")

    event_type = "rated rapid game"
    apply_event = False # Set this to True if you want to use a specific match type
    if apply_event:
        print(f"Event -> {event_type}")

    rating_range = (2000,9999)
    apply_rating = False # Set this to True if you want to use a rating range
    if apply_rating:
        print(f"Rating -> ({rating_range[0]},{rating_range[1]})")

    spawn_file_naming = "Processed-Games"
    print(f"Naming -> {spawn_file_naming}")

    signal = input("Enter \"START\" to prep data -> ")

    if signal != "START":
        exit()

def Convert_Position_Numpy(board, dtype=np.float32):
    """Convert a python-chess Board into a (17, 8, 8) NumPy array."""
    tensor = np.zeros((17,8,8), dtype=dtype)

    if board.turn == chess.WHITE:

        # MY SIDE PIECES
        for square in board.pieces(chess.PAWN,chess.WHITE):
            tensor[0,chess.square_rank(square),chess.square_file(square)]=1
        
        for square in board.pieces(chess.KNIGHT,chess.WHITE):
            tensor[1,chess.square_rank(square),chess.square_file(square)]=1
        
        for square in board.pieces(chess.BISHOP,chess.WHITE):
            tensor[2,chess.square_rank(square),chess.square_file(square)]=1
        
        for square in board.pieces(chess.ROOK,chess.WHITE):
            tensor[3,chess.square_rank(square),chess.square_file(square)]=1

        for square in board.pieces(chess.QUEEN,chess.WHITE):
            tensor[4,chess.square_rank(square),chess.square_file(square)]=1

        for square in board.pieces(chess.KING,chess.WHITE):
            tensor[5,chess.square_rank(square),chess.square_file(square)]=1

        # OPPONENT SIDE PIECES
        for square in board.pieces(chess.PAWN,chess.BLACK):
            tensor[6,chess.square_rank(square),chess.square_file(square)]=1
            
        for square in board.pieces(chess.KNIGHT,chess.BLACK):
            tensor[7,chess.square_rank(square),chess.square_file(square)]=1
            
        for square in board.pieces(chess.BISHOP,chess.BLACK):
            tensor[8,chess.square_rank(square),chess.square_file(square)]=1
            
        for square in board.pieces(chess.ROOK,chess.BLACK):
            tensor[9,chess.square_rank(square),chess.square_file(square)]=1
                
        for square in board.pieces(chess.QUEEN,chess.BLACK):
            tensor[10,chess.square_rank(square),chess.square_file(square)]=1
                
        for square in board.pieces(chess.KING,chess.BLACK):
            tensor[11,chess.square_rank(square),chess.square_file(square)]=1

        # MY SIDE CASTLING
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[12,:,:]=1
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[13,:,:]=1

        # OPPONENT SIDE CASTLING
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[14,:,:]=1
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[15,:,:]=1

        # EN PASSANT
        if board.ep_square is not None:
            tensor[16,chess.square_rank(board.ep_square),chess.square_file(board.ep_square)]=1
        
    
    if board.turn == chess.BLACK:

        # MY SIDE PIECES
        for square in board.pieces(chess.PAWN,chess.BLACK):
            tensor[0,7-chess.square_rank(square),chess.square_file(square)]=1
                
        for square in board.pieces(chess.KNIGHT,chess.BLACK):
            tensor[1,7-chess.square_rank(square),chess.square_file(square)]=1
                
        for square in board.pieces(chess.BISHOP,chess.BLACK):
            tensor[2,7-chess.square_rank(square),chess.square_file(square)]=1
                
        for square in board.pieces(chess.ROOK,chess.BLACK):
            tensor[3,7-chess.square_rank(square),chess.square_file(square)]=1
        
        for square in board.pieces(chess.QUEEN,chess.BLACK):
            tensor[4,7-chess.square_rank(square),chess.square_file(square)]=1
        
        for square in board.pieces(chess.KING,chess.BLACK):
            tensor[5,7-chess.square_rank(square),chess.square_file(square)]=1
        
        # OPPONENT SIDE PIECES
        for square in board.pieces(chess.PAWN,chess.WHITE):
            tensor[6,7-chess.square_rank(square),chess.square_file(square)]=1
                    
        for square in board.pieces(chess.KNIGHT,chess.WHITE):
            tensor[7,7-chess.square_rank(square),chess.square_file(square)]=1
                    
        for square in board.pieces(chess.BISHOP,chess.WHITE):
            tensor[8,7-chess.square_rank(square),chess.square_file(square)]=1
                    
        for square in board.pieces(chess.ROOK,chess.WHITE):
            tensor[9,7-chess.square_rank(square),chess.square_file(square)]=1
                        
        for square in board.pieces(chess.QUEEN,chess.WHITE):
            tensor[10,7-chess.square_rank(square),chess.square_file(square)]=1
                        
        for square in board.pieces(chess.KING,chess.WHITE):
            tensor[11,7-chess.square_rank(square),chess.square_file(square)]=1

        # MY SIDE CASTLING
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[12,:,:]=1
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[13,:,:]=1

        # OPPONENT SIDE CASTLING
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[14,:,:]=1
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[15,:,:]=1

        # EN PASSANT
        if board.ep_square is not None:
            tensor[16,7-chess.square_rank(board.ep_square),chess.square_file(board.ep_square)]=1

    return tensor


def Convert_Position(board):
    """Convert a python-chess Board into a (17, 8, 8) uint8 PyTorch tensor."""
    return torch.from_numpy(Convert_Position_Numpy(board, dtype=np.uint8))

# board = chess.Board("rnbqk2r/ppp2ppp/4pn2/8/2Pp4/3BPP2/PP1PN1PK/RNBQ1R2 b kq c3 0 7")

# print(board)
# tensor = Convert_Position(board)
# print(f"\nBoard checks\nShape -> {tensor.shape}")
# print(f"Type -> {tensor.dtype}")
# print(f"Pieces -> {tensor[:12].sum()}")
# print(f"My kC -> {tensor[12].sum()/64}")
# print(f"My qC -> {tensor[13].sum()/64}")
# print(f"Opponent kC -> {tensor[14].sum()/64}")
# print(f"Opponent qC -> {tensor[15].sum()/64}")
# print(f"En passant -> {tensor[16].sum()}")

def Convert_Outcome(result,turn):
    mod = 1
    if turn == chess.BLACK:
        mod = -1

    if result == "1/2-1/2":
        return 0

    if result == "1-0":
        return mod

    if result == "0-1":
        return -mod

def Convert_Move(turn,move):
    fro = move.from_square
    to = move.to_square
    if turn == chess.WHITE: # so promotion is always on squares 0-7
        fro = 56 - fro + 2*(fro % 8) # (to match the position flipping & not confuse the net) where n is the square number: 56 - n + 2*(n % 8) = vertically flipped square number
        to = 56 - to + 2*(to % 8)
    
    if move.promotion is None:
        return fro*64+to

    to +=1
    fro +=1
    if move.promotion == chess.QUEEN:
        return 4096+to*fro
    if move.promotion == chess.ROOK:
        return 4096+128+to*fro # 16x8=128 is the highest possible to*fro value (when promoting). This way, no overlap with other promotions
    if move.promotion == chess.BISHOP:
        return 4096+256+to*fro
    return 4096+384+to*fro

if __name__ == "__main__":

    class Filter(chess.pgn.GameBuilder):
        def end_headers(self):
            header = self.game.headers

            if apply_rating:
                w_elo = header.get("WhiteElo")
                b_elo = header.get("BlackElo")
                if w_elo == "?" or b_elo == "?":
                    w_elo = -1
                    b_elo = -1
                else:
                    w_elo = int(w_elo)
                    b_elo = int(b_elo)

                if not ((rating_range[0] < w_elo < rating_range[1]) and (rating_range[0] < b_elo < rating_range[1])):
                    return chess.pgn.SKIP

            if apply_event:
                if not (header.get("Event").lower() == event_type.lower()):
                    return chess.pgn.SKIP

            if not ( (header.get("Result") != "*") and (header.get("Termination").lower() != "time forfeit") ):
                return chess.pgn.SKIP

    turn = 0
    dead = False

    if database_file_name.endswith(".pgn.zst"):
        print("Beginning program...")
        with open(database_file_name,"rb") as compressed_file:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(compressed_file) as stream:
                text_stream = io.TextIOWrapper(stream, encoding="utf-8")
                while turn < turns and dead is False:
                    tensor_list = []
                    outcome_list = []
                    move_list = []

                    games_processed = 0
                    games_scanned = 0
                    while games_processed < games_per_turn:

                        game = chess.pgn.read_game(text_stream, Visitor=Filter)
                                
                        if game is None:
                            dead = True
                            break

                        games_scanned += 1
                        if games_scanned % 10000 == 0:
                            print(f"Scanned -> {games_scanned} | Processed -> {games_processed}/{games_per_turn}")

                        if game.next() is None:
                            continue
                                
                        board = chess.Board()
                        for move in game.mainline_moves():
                            tensor = Convert_Position(board)
                            outcome = Convert_Outcome(game.headers.get("Result"),board.turn)
                            move_value = Convert_Move(board.turn,move)

                            tensor_list.append(tensor)
                            outcome_list.append(outcome)
                            move_list.append(move_value)

                            board.push(move)
                        games_processed += 1

                    if not tensor_list:
                        break
                    turn += 1
                
                    x = torch.stack(tensor_list)
                    y = torch.tensor(outcome_list,dtype=torch.float32)
                    z = torch.tensor(move_list,dtype=torch.long)
                
                    save_name = f"{spawn_file_naming}-{turn}.pt"
                
                    torch.save({"tensors":x, "outcomes":y, "moves":z},save_name)
                    del x,y,z,tensor_list,outcome_list,move_list
                
                    print(f"\n>>> FILE SAVED <<<\nNAME -> {save_name}\nTURN -> {turn} of {turns}\nSCANNED -> {games_scanned}\nPROCESSED -> {games_processed}/{games_per_turn}")

    elif database_file_name.endswith(".pgn"):
        print("Beginning program...")
        with open(database_file_name) as games_file:
            while turn < turns and dead is False:
                tensor_list = []
                outcome_list = []
                move_list = []

                games_processed = 0
                games_scanned = 0

                while games_processed < games_per_turn:
                    game = chess.pgn.read_game(games_file, Visitor=Filter)

                    if game is None:
                        dead = True
                        break

                    games_scanned += 1
                    if games_scanned % 10000 == 0:
                        print(f"Scanned -> {games_scanned} | Processed -> {games_processed}/{games_per_turn}")

                    if game.next() is None:
                        continue

                    board = chess.Board()
                    for move in game.mainline_moves():
                        tensor = Convert_Position(board)
                        outcome = Convert_Outcome(game.headers.get("Result"),board.turn)
                        move_value = Convert_Move(board.turn,move)
                    
                        tensor_list.append(tensor)
                        outcome_list.append(outcome)
                        move_list.append(move_value)
                    
                        board.push(move)
                    games_processed += 1

                if not tensor_list:
                    break
                turn += 1

                x = torch.stack(tensor_list)
                y = torch.tensor(outcome_list,dtype=torch.float32)
                z = torch.tensor(move_list,dtype=torch.long)
                                
                save_name = f"{spawn_file_naming}-{turn}.pt"
                                
                torch.save({"tensors":x, "outcomes":y, "moves":z},save_name)
                del x,y,z,tensor_list,outcome_list,move_list
                                
                print(f"\n>>> FILE SAVED <<<\nNAME -> {save_name}\nTURN -> {turn} of {turns}\nSCANNED -> {games_scanned}\nPROCESSED -> {games_processed}/{games_per_turn}")

    else:
        print("ERROR: Database file must end in .pgn or .pgn.zst.")
        exit()

        turn += 1

    print(f"\n>>> PROGRAM FINISHED <<<")