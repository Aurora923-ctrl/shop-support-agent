-- Apply only after anonymous demo data has been reset or assigned to real users.
ALTER TABLE conversations
  ADD CONSTRAINT fk_conversations_user
  FOREIGN KEY (user_id) REFERENCES users (id);
