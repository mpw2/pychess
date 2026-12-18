
class HumanAgent:
    def __init__(self,env):

        self.env = env
       
    def choose_move(self,moves):

        print(self.env)
        text = input("Enter a move: ")
        # written moves like "e2e4" or "Ng1f3"; None if it can't be read
        return self.env.parseMove(text.strip())
